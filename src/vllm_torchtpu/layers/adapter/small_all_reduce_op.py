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
"""Small TP all-reduces and DP MoE combines through the Pallas kernels in
``kernels/experimental/small_collectives``.

``prebuild`` builds both ops over the expert-parallel mesh at model load. The
device communicator then hands a 2-D bf16 block of at most ``MAX_ROWS`` rows
(an all-reduce) or ``COMBINE_MAX_ROWS`` rows per engine (a DP combine) to a
kernel and anything else to vLLM's collective.

The choice reads the token count, so in torch it is taken only in a trace that
the backbone warmup forks per token bucket (``compilation.shape_variants``).
Both sides of the fork lift the same rank buffer, as the warmup requires to
hand a bucket's executable from one trace to the other.

A trace compiled outside that warmup -- the MTP drafter's step-0 and loop-step
programs -- cannot fork: vLLM compiles its one FX graph for every bucket, and a
token-count branch would freeze at the bucket traced first. With
TPU_SMALL_ALL_REDUCE_DRAFT those traces call a second op that takes the choice
inside JAX instead, where each bucket is exported at its concrete shape: the
kernel up to the row cap, XLA's all-reduce (``psum``) above it. Without the
flag, and in eager mode, they keep vLLM's collective.

With TPU_SMALL_ALL_REDUCE_VALID_ROWS a backbone block that has the two-shot
kernel's fold path (``all_reduce.fold_geometry``) is handed the step's
valid-row count from the token-padding mask: up to ``fold_rows`` valid rows
are folded into one row tile and only that moves, padding rows coming out +0;
more valid rows run the plain two-shot. Valid rows are bitwise the plain
kernel's either way. The count is the same on every TP rank (the ranks share
the step's tokens). The drafter traces keep the sized op: the mask describes
the target step's rows.

With TPU_SMALL_ALL_REDUCE_CHIP_PAIRS=<rows> every kernel all-reduce of at
least <rows> rows (up to the row cap) runs the two-shot by chip pairs
(``all_reduce`` form "pairs"): each chip adds its two cores' blocks first and
sends one piece over ICI per chip. Such a block skips the valid-rows
all-reduce. At prebuild every rank checks that mesh indices 2i and 2i + 1 are
the two cores of one chip, and the pairs form runs once at the row cap on
known blocks; any rank's failure raises on every rank.

With TPU_FUSED_OPROJ_AR a row-parallel per-channel FP8 layer served by the
weight-streaming kernel (TPU_FP8_LINEAR_PALLAS) whose output this all-reduce
would sum -- attention's o_proj -- takes ``row_parallel_or`` instead: one kernel
for the matmul and the all-reduce (kernels/quantized_matmul/
fp8_oproj_all_reduce.py), bitwise the two-call path, for blocks of at most
16 rows inside the warmup (TPU_FUSED_OPROJ_AR_MAX_ROWS raises the cap up to
96 rows, where the two-call path's matmul is XLA's). Everything else keeps the
layer's own forward.
"""

import contextlib
import faulthandler
import os

import jax
import torch
from jax.sharding import NamedSharding, PartitionSpec

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    get_ep_group,
)
from vllm_torchtpu.distributed.sharded_jax_op import sharded_jax_op
from vllm_torchtpu.kernels.experimental import rotated_collectives
from vllm_torchtpu.kernels.experimental.moe_tp_decode.all_reduce import (
    check_chip_pairs,
)
from vllm_torchtpu.kernels.experimental.small_collectives import (
    all_gather,
    all_reduce,
    reduce_scatter,
)
from vllm_torchtpu.kernels.experimental.small_collectives.common import LANES
from vllm_torchtpu.kernels.quantized_matmul import fp8_oproj_all_reduce
from vllm_torchtpu.layers.adapter import token_padding
from vllm_torchtpu.layers.adapter.linear_common import (
    FP8_PALLAS_N_ATTR,
    FP8_PALLAS_WEIGHT,
    KEEP_VLLM_LAYOUT_ATTR,
    PREQUANT_ATTR,
)
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Largest TP all-reduce, in rows, the kernel takes: at H=4096 bf16 on 8 cores
# two-shot beats XLA through 96 rows, loses from 128 (j-e6f25e61, j-de6349e8).
MAX_ROWS = 96
# Largest DP combine, in rows per engine, the reduce-scatter takes: it beats
# XLA through 24 rows, ties at 32 and loses at 64 (j-de6349e8).
COMBINE_MAX_ROWS = 24
# A wrong rank or mesh hangs the chip-pair self-test: dump every stack and exit.
SELFTEST_TIMEOUT_S = 300


def max_rows() -> int:
    """The all-reduce row cap: TPU_SMALL_ALL_REDUCE_MAX_ROWS, else MAX_ROWS."""
    return envs.TPU_SMALL_ALL_REDUCE_MAX_ROWS or MAX_ROWS


def fused_limit_m() -> int:
    """The fused o_proj + all-reduce hard limit: 96 by default, 256 when opted in."""
    if envs.TPU_FUSED_OPROJ_AR_ABOVE_96:
        return fp8_oproj_all_reduce.EXTENDED_LIMIT_M
    return fp8_oproj_all_reduce.LIMIT_M


def fused_max_rows() -> int:
    """The fused o_proj + all-reduce row cap: TPU_FUSED_OPROJ_AR_MAX_ROWS, at most
    the kernel's limit."""
    return min(
        envs.TPU_FUSED_OPROJ_AR_MAX_ROWS or fp8_oproj_all_reduce.MAX_M,
        fused_limit_m(),
    )


DP_LANE_AXIS_NAME = "dp_lane"

_AR_OP = None
# The all-reduce for traces outside the backbone warmup: the row choice is
# made per exported bucket inside JAX (TPU_SMALL_ALL_REDUCE_DRAFT).
_AR_SIZED_OP = None
_RS_OP = None
# The valid-rows all-reduce (TPU_SMALL_ALL_REDUCE_VALID_ROWS) and the bf16 row
# tile its fold path folds into.
_AR_VALID_OP = None
_VALID_TILE_ROWS = 0
# This core's TP/mesh index as an int32 [1] device tensor: the kernels take it
# as data (see small_collectives/common.py). Under TPU_SMALL_ALL_REDUCE_DP_TP on
# a 2-D (dp_lane, d) mesh, _RANK == _TP_RANK holds mesh_index % tp_size and
# _DP_LANE holds mesh_index // tp_size.
_RANK = None
_TP_RANK = None
_DP_LANE = None
_CORES = 0
_MESH_RANKS: tuple[int, ...] = ()
_TP_GROUP_RANKS: tuple[int, ...] = ()
# Blocks of at least this many rows take the chip-pair two-shot (0: none).
_PAIR_ROWS = 0
# Whether the DP group is the mesh, so its combine may take the kernel.
_DP_COMBINE = False
# The fused row-parallel FP8 matmul + all-reduce (TPU_FUSED_OPROJ_AR); built
# when TP all-reduce is armed (either TP == mesh or 2-D DP x TP mesh).
_MM_AR_OP = None
# The same kernel with the value up-projection first (TPU_FUSED_UV_OPROJ).
_UV_MM_AR_OP = None
_UV_SCALED_MM_AR_OP = None
# Tiny f32 one-shot VMEM collectives for vocab-parallel sampling
# (TPU_SAMPLER_VP_SMALL_COLL).
MAX_F32_SMALL_ELEMS = 4096
_AR_F32_OP = None
_AG_F32_OP = None
# The fused vocab-parallel top-p threshold search, one op per radix schedule
# (radix bits, low skip bits), over this mesh (TP == mesh only).
_TOPP_SEARCH_MESH = None
_TOPP_SEARCH_OPS: dict[tuple[int, int], object] = {}
# Symbolic-row-safe small all-gathers for MTP drafter graphs (compiled once
# with dynamic dim 0 and specialized per bucket in JAX):
# - _AG_PAIR_F32_OP: [rows, 2] f32 -> [tp, rows, 2] f32 via VMEM one-shot AG.
# - _AG_BF16_COLS_OP: [rows, cols] bf16 -> [rows, tp * cols] bf16 via VMEM
#   one-shot AG (rows <= 32) or HBM chip-pair AG (32 < rows <= 128).
_AG_PAIR_F32_OP = None
_AG_BF16_COLS_OP = None
_TP_ALL_REDUCE = False
# Set while tracing MtpFusedLoop whose compile_sizes are all guaranteed
# <= min(fused_max_rows(), fused_limit_m()), so uv_oproj_fits can check
# static geometry without comparing symbolic rows.
_IN_MTP_FUSED_LOOP = False


@contextlib.contextmanager
def mtp_fused_loop_scope(enabled: bool):
    global _IN_MTP_FUSED_LOOP
    prev = _IN_MTP_FUSED_LOOP
    if enabled:
        _IN_MTP_FUSED_LOOP = True
    try:
        yield
    finally:
        _IN_MTP_FUSED_LOOP = prev


def _build_f32_all_reduce(mesh, lane_axis: str | None = None):
    """One-shot VMEM f32 all-reduce of a [rows, 128] block over ``mesh``."""
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    suffix = "_dp_tp" if lane_axis is not None else ""
    op_name = f"pallas::small_all_reduce_f32{suffix}"

    if lane_axis is not None:

        def body_lane(block, rank, lane):
            return all_reduce.small_all_reduce(
                block,
                num_cores=n,
                axis=EP_AXIS_NAME,
                rank=rank,
                lane_axis=lane_axis,
                lane=lane,
                form="oneshot",
            )

        def fn_lane(x: jax.Array, rank: jax.Array, lane: jax.Array) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )(x, rank, lane)

        return sharded_jax_op(
            op_name,
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec, spec, spec),
            output_partition_specs=spec,
            fake=lambda x, rank, lane: torch.empty_like(x),
        )

    def body(block, rank):
        return all_reduce.small_all_reduce(
            block, num_cores=n, axis=EP_AXIS_NAME, rank=rank, form="oneshot"
        )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    return sharded_jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=lambda x, rank: torch.empty_like(x),
    )


def _build_f32_topp_search(mesh, radix_bits: int, low_skip_bits: int):
    """`vp_topp_threshold_search` over ``mesh``: each core's f32 [rows, n_pad]
    probability shard and f32 [rows] top_p to the f32 [rows] threshold."""
    from vllm_torchtpu.kernels.vp_spec_verify_pallas import vp_topp_threshold_search

    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)

    def body(probs, top_p, rank):
        return vp_topp_threshold_search(
            probs,
            top_p,
            rank,
            num_cores=n,
            axis=EP_AXIS_NAME,
            collective_id=all_reduce.COLLECTIVE_ID,
            radix_bits=radix_bits,
            low_skip_bits=low_skip_bits,
        )

    def fn(probs: jax.Array, top_p: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(probs, top_p, rank)

    return sharded_jax_op(
        f"pallas::vp_topp_search_r{radix_bits}_s{low_skip_bits}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec),
        output_partition_specs=spec,
        fake=lambda probs, top_p, rank: torch.empty_like(top_p),
    )


def _build_f32_all_gather(mesh, lane_axis: str | None = None):
    """One-shot VMEM f32 all-gather of a [rows, 128] block over ``mesh``."""
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    suffix = "_dp_tp" if lane_axis is not None else ""
    op_name = f"pallas::small_all_gather_f32{suffix}"

    if lane_axis is not None:

        def body_lane(block, rank, lane):
            return all_reduce.small_all_gather_vmem(
                block,
                num_cores=n,
                axis=EP_AXIS_NAME,
                rank=rank,
                lane_axis=lane_axis,
                lane=lane,
            )

        def fn_lane(x: jax.Array, rank: jax.Array, lane: jax.Array) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )(x, rank, lane)

        return sharded_jax_op(
            op_name,
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec, spec, spec),
            output_partition_specs=spec,
            fake=lambda x, rank, lane: x.new_empty((n * x.shape[0], x.shape[1])),
        )

    def body(block, rank):
        return all_reduce.small_all_gather_vmem(
            block, num_cores=n, axis=EP_AXIS_NAME, rank=rank
        )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    return sharded_jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=lambda x, rank: x.new_empty((n * x.shape[0], x.shape[1])),
    )


def _build_f32_pair_all_gather(mesh, lane_axis: str | None = None):
    """Symbolic-row-safe f32 pair all-gather: `[rows, 2]` -> `[n, rows, 2]`.

    Takes the concrete bucket shape inside JAX (like `_AR_SIZED_OP`), routing
    small blocks (`numel <= MAX_F32_SMALL_ELEMS`) through `small_all_gather_vmem`
    and larger blocks through `jax.lax.all_gather`.
    """
    import jax.numpy as jnp

    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    suffix = "_dp_tp" if lane_axis is not None else ""
    op_name = f"pallas::small_all_gather_pair_f32{suffix}"

    def _run_ag(block, rank, lane=None):
        rows, width = block.shape
        numel = rows * width
        if 0 < numel <= MAX_F32_SMALL_ELEMS:
            tile = 8 * LANES
            padded = ((numel + tile - 1) // tile) * tile
            flat = block.reshape(-1)
            if padded > numel:
                flat = jnp.pad(flat, (0, padded - numel))
            kw = {"lane_axis": lane_axis, "lane": lane} if lane_axis is not None else {}
            gathered = all_reduce.small_all_gather_vmem(
                flat.reshape(padded // LANES, LANES),
                num_cores=n,
                axis=EP_AXIS_NAME,
                rank=rank,
                **kw,
            )
            return gathered.reshape(n, padded)[:, :numel].reshape(n, rows, width)
        return jax.lax.all_gather(block, EP_AXIS_NAME, axis=0, tiled=False)

    if lane_axis is not None:

        def body_lane(block, rank, lane):
            return _run_ag(block, rank, lane)

        def fn_lane(x: jax.Array, rank: jax.Array, lane: jax.Array) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )(x, rank, lane)

        return sharded_jax_op(
            op_name,
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec, spec, spec),
            output_partition_specs=spec,
            fake=lambda x, rank, lane: x.new_empty((n, x.shape[0], x.shape[1])),
        )

    def body(block, rank):
        return _run_ag(block, rank)

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    return sharded_jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=lambda x, rank: x.new_empty((n, x.shape[0], x.shape[1])),
    )


def _build_bf16_cols_all_gather(
    mesh, pair_rows: int = 0, lane_axis: str | None = None
):
    """Symbolic-row-safe bf16 column all-gather: `[rows, cols]` -> `[rows, n * cols]`.

    At concrete export shape inside JAX:
    - `1 <= rows <= 32` (`cols % 128 == 0`): one-shot VMEM `small_all_gather_vmem`
      (reshaping e.g. `8x768 -> 16x384` with zero padding when divisible by
      `16 * 128`, or padding rows to a multiple of 16).
    - `32 < rows <= 128` (`numel % (2 * 8 * 128) == 0`): HBM `small_all_gather`
      over bitcast `uint32` words (`mode="pairs"` when chip pairs are verified
      and `n >= 4` even, else `"oneshot"`).
    - Otherwise: `jax.lax.all_gather`.
    """
    import jax.numpy as jnp

    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    suffix = "_dp_tp" if lane_axis is not None else ""
    op_name = f"pallas::small_all_gather_bf16_cols{suffix}"
    hbm_operand = bool(envs.TPU_SMALL_COLL_HBM_OPERAND)
    use_pairs = pair_rows > 0 and n >= 4 and (n % 2 == 0)

    def _run_ag(block, rank, lane=None):
        rows, cols = block.shape
        numel = rows * cols
        kw = {"lane_axis": lane_axis, "lane": lane} if lane_axis is not None else {}
        if 1 <= rows <= 32 and cols > 0 and cols % LANES == 0:
            if rows % 16 == 0:
                gathered = all_reduce.small_all_gather_vmem(
                    block, num_cores=n, axis=EP_AXIS_NAME, rank=rank, **kw
                ).reshape(n, rows, cols)
            elif numel % (16 * LANES) == 0:
                gathered = all_reduce.small_all_gather_vmem(
                    block.reshape(16, numel // 16),
                    num_cores=n,
                    axis=EP_AXIS_NAME,
                    rank=rank,
                    **kw,
                ).reshape(n, rows, cols)
            else:
                r_pad = ((rows + 15) // 16) * 16
                padded = jnp.pad(block, ((0, r_pad - rows), (0, 0)))
                gathered = all_reduce.small_all_gather_vmem(
                    padded, num_cores=n, axis=EP_AXIS_NAME, rank=rank, **kw
                ).reshape(n, r_pad, cols)[:, :rows, :]
        elif 32 < rows <= 128 and numel > 0 and numel % (2 * 8 * LANES) == 0:
            u32 = jax.lax.bitcast_convert_type(block.reshape(-1, 2), jnp.uint32)
            out_u32 = all_gather.small_all_gather(
                u32,
                num_cores=n,
                axis=EP_AXIS_NAME,
                rank=rank,
                collective_id=all_gather.COLLECTIVE_ID,
                hbm_operand=hbm_operand,
                mode="pairs" if use_pairs else "oneshot",
                **kw,
            )
            gathered = jax.lax.bitcast_convert_type(
                out_u32, jnp.bfloat16
            ).reshape(n, rows, cols)
        else:
            gathered = jax.lax.all_gather(block, EP_AXIS_NAME, axis=0, tiled=False)
        return jnp.transpose(gathered, (1, 0, 2)).reshape(rows, n * cols)

    if lane_axis is not None:

        def body_lane(block, rank, lane):
            return _run_ag(block, rank, lane)

        def fn_lane(x: jax.Array, rank: jax.Array, lane: jax.Array) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )(x, rank, lane)

        return sharded_jax_op(
            op_name,
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec, spec, spec),
            output_partition_specs=spec,
            fake=lambda x, rank, lane: x.new_empty((x.shape[0], n * x.shape[1])),
        )

    def body(block, rank):
        return _run_ag(block, rank)

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    return sharded_jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=lambda x, rank: x.new_empty((x.shape[0], n * x.shape[1])),
    )


def _build_all_reduce(
    mesh,
    psum_above: int | None = None,
    pair_rows: int = 0,
    lane_axis: str | None = None,
):
    """The all-reduce op over ``mesh``. With ``psum_above``, a block of more
    rows than that is summed by XLA's all-reduce instead of the kernel: the
    block's rows are concrete when JAX exports each bucket, so the choice
    leaves no guard on the caller's trace. Blocks of at least ``pair_rows``
    rows take the chip-pair two-shot (0: none)."""
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    suffix = "_dp_tp" if lane_axis is not None else ""
    op_name = (
        f"pallas::small_all_reduce{suffix}"
        if psum_above is None
        else f"pallas::small_all_reduce_or_psum{suffix}"
    )

    if lane_axis is not None:

        def body_lane(block, rank, lane):
            if psum_above is not None and block.shape[0] > psum_above:
                return jax.lax.psum(block, EP_AXIS_NAME)
            return all_reduce.small_all_reduce(
                block,
                num_cores=n,
                axis=EP_AXIS_NAME,
                rank=rank,
                lane_axis=lane_axis,
                lane=lane,
                pair_rows=pair_rows,
            )

        def fn_lane(x: jax.Array, rank: jax.Array, lane: jax.Array) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec, spec, spec),
                out_specs=spec,
                check_vma=False,
            )(x, rank, lane)

        def fake_lane(x, rank, lane):
            return torch.empty_like(x)

        return sharded_jax_op(
            op_name,
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec, spec, spec),
            output_partition_specs=spec,
            fake=fake_lane,
        )

    def body(block, rank):
        if psum_above is not None and block.shape[0] > psum_above:
            return jax.lax.psum(block, EP_AXIS_NAME)
        return all_reduce.small_all_reduce(
            block, num_cores=n, axis=EP_AXIS_NAME, rank=rank, pair_rows=pair_rows
        )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    def fake(x, rank):
        return torch.empty_like(x)

    return sharded_jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=fake,
    )


def _build_valid_rows_all_reduce(mesh, tile_rows: int, lane_axis: str | None = None):
    """The all-reduce op over ``mesh`` that moves only a block's valid rows:
    fn(x [rows, hidden], n_valid [1], rank [1] [, lane [1]]) per core."""
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)

    if lane_axis is not None:

        def body_lane(block, n_valid, rank, lane):
            return all_reduce.small_all_reduce_valid_rows(
                block,
                n_valid,
                rank,
                num_cores=n,
                axis=EP_AXIS_NAME,
                tile_rows=tile_rows,
                lane_axis=lane_axis,
                lane=lane,
            )

        def fn_lane(
            x: jax.Array, n_valid: jax.Array, rank: jax.Array, lane: jax.Array
        ) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec,) * 4,
                out_specs=spec,
                check_vma=False,
            )(x, n_valid, rank, lane)

        def fake_lane(x, n_valid, rank, lane):
            return torch.empty_like(x)

        return sharded_jax_op(
            "pallas::small_all_reduce_valid_rows_dp_tp",
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec,) * 4,
            output_partition_specs=spec,
            fake=fake_lane,
        )

    def body(block, n_valid, rank):
        return all_reduce.small_all_reduce_valid_rows(
            block, n_valid, rank, num_cores=n, axis=EP_AXIS_NAME, tile_rows=tile_rows
        )

    def fn(x: jax.Array, n_valid: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )(x, n_valid, rank)

    def fake(x, n_valid, rank):
        return torch.empty_like(x)

    return sharded_jax_op(
        "pallas::small_all_reduce_valid_rows",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec),
        output_partition_specs=spec,
        fake=fake,
    )


def _build_matmul_all_reduce(
    mesh,
    waves: bool,
    max_m: int,
    lane_axis: str | None = None,
    pair_rows: int = 0,
    ag_pair_rows: int = 0,
    wire: str = "bf16",
    fast_pairs: bool = False,
    oneshot_pairs_max_m: int = 0,
):
    """The fused op over ``mesh``: fn(x [rows, k] bf16, w [k, n] fp8, w_s [n] f32,
    rank int32 [1] [, lane int32 [1]]) per core -> the sum over the cores of
    x @ w * scales, [rows, n]."""
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    limit_m = max(fp8_oproj_all_reduce.LIMIT_M, max_m)

    if lane_axis is not None:

        def body_lane(x, w, w_s, rank, lane):
            return fp8_oproj_all_reduce.fp8_matmul_all_reduce(
                x,
                w,
                w_s,
                rank,
                num_cores=n,
                axis=EP_AXIS_NAME,
                lane_axis=lane_axis,
                lane=lane,
                waves=waves,
                pair_rows=pair_rows,
                ag_pair_rows=ag_pair_rows,
                wire=wire,
                fast_pairs=fast_pairs,
                oneshot_pairs_max_m=oneshot_pairs_max_m,
                max_m=max_m,
                limit_m=limit_m,
            )

        def fn_lane(
            x: jax.Array,
            w: jax.Array,
            w_s: jax.Array,
            rank: jax.Array,
            lane: jax.Array,
        ) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec,) * 5,
                out_specs=spec,
                check_vma=False,
            )(x, w, w_s, rank, lane)

        def fake_lane(x, w, w_s, rank, lane):
            return x.new_empty((x.shape[0], w.shape[1]))

        return sharded_jax_op(
            "pallas::fp8_matmul_all_reduce_dp_tp",
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec,) * 5,
            output_partition_specs=spec,
            fake=fake_lane,
        )

    def body(x, w, w_s, rank):
        return fp8_oproj_all_reduce.fp8_matmul_all_reduce(
            x,
            w,
            w_s,
            rank,
            num_cores=n,
            axis=EP_AXIS_NAME,
            waves=waves,
            pair_rows=pair_rows,
            ag_pair_rows=ag_pair_rows,
            wire=wire,
            fast_pairs=fast_pairs,
            oneshot_pairs_max_m=oneshot_pairs_max_m,
            max_m=max_m,
            limit_m=limit_m,
        )

    def fn(x: jax.Array, w: jax.Array, w_s: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec,) * 4, out_specs=spec, check_vma=False
        )(x, w, w_s, rank)

    def fake(x, w, w_s, rank):
        return x.new_empty((x.shape[0], w.shape[1]))

    return sharded_jax_op(
        "pallas::fp8_matmul_all_reduce",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * 4,
        output_partition_specs=spec,
        fake=fake,
    )


def _build_uv_matmul_all_reduce(
    mesh,
    waves: bool,
    max_m: int,
    scaled: bool = False,
    lane_axis: str | None = None,
    pair_rows: int = 0,
    ag_pair_rows: int = 0,
    wire: str = "bf16",
    fast_pairs: bool = False,
    oneshot_pairs_max_m: int = 0,
):
    """The fused op with W_UV first: fn(x_lat [rows, heads * latent], w_uv [heads,
    latent, v], [w_uv_s,] w [heads * v, n] fp8, w_s [n] f32, rank int32 [1]
    [, lane int32 [1]]) per core -> the sum over the cores of
    bf16(per-head x_lat @ w_uv [* w_uv_s]) @ w * scales, [rows, n]."""
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    limit_m = max(fp8_oproj_all_reduce.LIMIT_M, max_m)

    if scaled:
        if lane_axis is not None:

            def body_scaled_lane(x_lat, w_uv, w_uv_s, w, w_s, rank, lane):
                return fp8_oproj_all_reduce.fp8_uv_matmul_all_reduce(
                    x_lat,
                    w_uv,
                    w,
                    w_s,
                    rank,
                    num_cores=n,
                    axis=EP_AXIS_NAME,
                    out_dtype=jax.numpy.bfloat16,
                    lane_axis=lane_axis,
                    lane=lane,
                    w_uv_scale=w_uv_s,
                    waves=waves,
                    pair_rows=pair_rows,
                    ag_pair_rows=ag_pair_rows,
                    wire=wire,
                    fast_pairs=fast_pairs,
                    oneshot_pairs_max_m=oneshot_pairs_max_m,
                    max_m=max_m,
                    limit_m=limit_m,
                )

            def fn_scaled_lane(
                x_lat: jax.Array,
                w_uv: jax.Array,
                w_uv_s: jax.Array,
                w: jax.Array,
                w_s: jax.Array,
                rank: jax.Array,
                lane: jax.Array,
            ) -> jax.Array:
                return jax.shard_map(
                    body_scaled_lane,
                    mesh=mesh,
                    in_specs=(spec,) * 7,
                    out_specs=spec,
                    check_vma=False,
                )(x_lat, w_uv, w_uv_s, w, w_s, rank, lane)

            def fake_scaled_lane(x_lat, w_uv, w_uv_s, w, w_s, rank, lane):
                return x_lat.new_empty(
                    (x_lat.shape[0], w.shape[1]), dtype=torch.bfloat16
                )

            return sharded_jax_op(
                "pallas::fp8_uv_scaled_matmul_all_reduce_dp_tp",
                fn_scaled_lane,
                mesh=mesh,
                input_partition_specs=(spec,) * 7,
                output_partition_specs=spec,
                fake=fake_scaled_lane,
            )

        def body_scaled(x_lat, w_uv, w_uv_s, w, w_s, rank):
            return fp8_oproj_all_reduce.fp8_uv_matmul_all_reduce(
                x_lat,
                w_uv,
                w,
                w_s,
                rank,
                num_cores=n,
                axis=EP_AXIS_NAME,
                out_dtype=jax.numpy.bfloat16,
                w_uv_scale=w_uv_s,
                waves=waves,
                pair_rows=pair_rows,
                ag_pair_rows=ag_pair_rows,
                wire=wire,
                fast_pairs=fast_pairs,
                oneshot_pairs_max_m=oneshot_pairs_max_m,
                max_m=max_m,
                limit_m=limit_m,
            )

        def fn_scaled(
            x_lat: jax.Array,
            w_uv: jax.Array,
            w_uv_s: jax.Array,
            w: jax.Array,
            w_s: jax.Array,
            rank: jax.Array,
        ) -> jax.Array:
            return jax.shard_map(
                body_scaled,
                mesh=mesh,
                in_specs=(spec,) * 6,
                out_specs=spec,
                check_vma=False,
            )(x_lat, w_uv, w_uv_s, w, w_s, rank)

        def fake_scaled(x_lat, w_uv, w_uv_s, w, w_s, rank):
            return x_lat.new_empty((x_lat.shape[0], w.shape[1]), dtype=torch.bfloat16)

        return sharded_jax_op(
            "pallas::fp8_uv_scaled_matmul_all_reduce",
            fn_scaled,
            mesh=mesh,
            input_partition_specs=(spec,) * 6,
            output_partition_specs=spec,
            fake=fake_scaled,
        )

    if lane_axis is not None:

        def body_lane(x_lat, w_uv, w, w_s, rank, lane):
            return fp8_oproj_all_reduce.fp8_uv_matmul_all_reduce(
                x_lat,
                w_uv,
                w,
                w_s,
                rank,
                num_cores=n,
                axis=EP_AXIS_NAME,
                out_dtype=jax.numpy.bfloat16,
                lane_axis=lane_axis,
                lane=lane,
                waves=waves,
                pair_rows=pair_rows,
                ag_pair_rows=ag_pair_rows,
                wire=wire,
                fast_pairs=fast_pairs,
                oneshot_pairs_max_m=oneshot_pairs_max_m,
                max_m=max_m,
                limit_m=limit_m,
            )

        def fn_lane(
            x_lat: jax.Array,
            w_uv: jax.Array,
            w: jax.Array,
            w_s: jax.Array,
            rank: jax.Array,
            lane: jax.Array,
        ) -> jax.Array:
            return jax.shard_map(
                body_lane,
                mesh=mesh,
                in_specs=(spec,) * 6,
                out_specs=spec,
                check_vma=False,
            )(x_lat, w_uv, w, w_s, rank, lane)

        def fake_lane(x_lat, w_uv, w, w_s, rank, lane):
            return x_lat.new_empty((x_lat.shape[0], w.shape[1]), dtype=torch.bfloat16)

        return sharded_jax_op(
            "pallas::fp8_uv_matmul_all_reduce_dp_tp",
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec,) * 6,
            output_partition_specs=spec,
            fake=fake_lane,
        )

    def body(x_lat, w_uv, w, w_s, rank):
        return fp8_oproj_all_reduce.fp8_uv_matmul_all_reduce(
            x_lat,
            w_uv,
            w,
            w_s,
            rank,
            num_cores=n,
            axis=EP_AXIS_NAME,
            out_dtype=jax.numpy.bfloat16,
            waves=waves,
            pair_rows=pair_rows,
            ag_pair_rows=ag_pair_rows,
            wire=wire,
            fast_pairs=fast_pairs,
            oneshot_pairs_max_m=oneshot_pairs_max_m,
            max_m=max_m,
            limit_m=limit_m,
        )

    def fn(
        x_lat: jax.Array,
        w_uv: jax.Array,
        w: jax.Array,
        w_s: jax.Array,
        rank: jax.Array,
    ) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec,) * 5, out_specs=spec, check_vma=False
        )(x_lat, w_uv, w, w_s, rank)

    def fake(x_lat, w_uv, w, w_s, rank):
        return x_lat.new_empty((x_lat.shape[0], w.shape[1]), dtype=torch.bfloat16)

    return sharded_jax_op(
        "pallas::fp8_uv_matmul_all_reduce",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,) * 5,
        output_partition_specs=spec,
        fake=fake,
    )


def _build_reduce_scatter(mesh):
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)

    def body(block, rank):
        return reduce_scatter.small_reduce_scatter(
            block, num_cores=n, axis=EP_AXIS_NAME, rank=rank
        )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    def fake(x, rank):
        return x.new_empty((x.shape[0] // n, x.shape[1]))

    return sharded_jax_op(
        "pallas::small_reduce_scatter",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
        fake=fake,
    )


def _gather(obj) -> list:
    """all_gather_object over the EP group's CPU group, in group rank order."""
    group = get_ep_group()
    assert group is not None
    seen = [None] * int(group.world_size)
    torch.distributed.all_gather_object(seen, obj, group=group.cpu_group)
    return seen


def _chip_places(
    mesh, mesh_index: int, gather=None, who: str = "small all-reduce"
) -> list[tuple[tuple[int, ...], int]]:
    """(chip coords, core on chip) at each index of ``mesh``. Its devices
    carry ids only (get_pallas_mesh builds them from the process group), so
    every rank reports its own JAX device, the one TPU device its process
    addresses, and it must be the mesh's device at the rank's index.
    ``gather`` all-gathers one object per rank over the process group the
    mesh was built from (default: the EP group); ``who`` names the caller in
    the error. The one source of the device-to-chip mapping for every op that
    addresses peers by chip. Collective."""
    device = jax.local_devices()[0]
    mine = dict(
        mesh_index=mesh_index,
        id=int(device.id),
        coords=tuple(device.coords),
        core=int(device.core_on_chip),
    )
    seen = sorted((gather or _gather)(mine), key=lambda s: s["mesh_index"])
    ids = [int(d.id) for d in mesh.devices.flat]
    if [(s["mesh_index"], s["id"]) for s in seen] != list(enumerate(ids)):
        raise RuntimeError(
            f"{who}: the ranks' JAX devices {seen} are not the "
            f"mesh's devices {ids} in mesh order"
        )
    return [(s["coords"], s["core"]) for s in seen]


def rotated_places(
    mesh, mesh_index: int, flag: str, what: str, gather=None
) -> list | None:
    """(chip coords, core on chip) per index of ``mesh`` when the rotated
    collectives (kernels/experimental/rotated_collectives.py) can run over it,
    else None with the reason logged under ``flag``; ``what`` names the
    collectives that run rotated, for the log. Shared by every switch that
    arms them, so the MoE and attention paths agree on the mapping.
    Collective (see _chip_places); the same answer on every rank."""
    size = int(mesh.size)
    if size not in rotated_collectives.SUPPORTED_CORES:
        supported = " or ".join(str(c) for c in rotated_collectives.SUPPORTED_CORES)
        reason = f"the mesh has {size} cores, not {supported}"
    else:
        try:
            places = _chip_places(mesh, mesh_index, gather, who=flag)
            rotated_collectives.Layout(places)
        except (RuntimeError, ValueError) as e:
            reason = str(e)
        else:
            logger.info("%s: %s run rotated over %s", flag, what, places)
            return places
    logger.warning("%s: %s; XLA's collectives", flag, reason)
    return None


def _selftest_pairs(
    mesh,
    mesh_index: int,
    rows: int,
    hidden: int,
    lane_axis: str | None = None,
) -> bool:
    """Whether the chip-pair two-shot, run once through ``mesh`` and the rank
    operand on all_reduce.selftest_blocks, gives this rank the exact sum.
    Collective: every rank makes the same call."""
    from torch_tpu._internal import pallas

    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    sharding = NamedSharding(mesh, spec)
    assert _RANK is not None, "the selftest runs after the rank buffer is built"

    if lane_axis is not None:
        assert _DP_LANE is not None

        def body_lane(block, rank, lane):
            return all_reduce.small_all_reduce(
                block,
                num_cores=n,
                axis=EP_AXIS_NAME,
                rank=rank,
                lane_axis=lane_axis,
                lane=lane,
                form="pairs",
            )

        sharded_lane = jax.shard_map(
            body_lane,
            mesh=mesh,
            in_specs=(spec, spec, spec),
            out_specs=spec,
            check_vma=False,
        )

        def fn_lane(x: jax.Array, rank: jax.Array, lane: jax.Array) -> jax.Array:
            return sharded_lane(
                jax.device_put(x, sharding),
                jax.device_put(rank, sharding),
                jax.device_put(lane, sharding),
            )

        # pyrefly: ignore[no-matching-overload]
        op = pallas.jax_op(
            "pallas::small_all_reduce_pairs_selftest_dp_tp",
            fn_lane,
            mesh=mesh,
            input_partition_specs=(spec, spec, spec),
            output_partition_specs=spec,
        )
        op.register_fake(lambda x, rank, lane: torch.empty_like(x))
        base = all_reduce.selftest_blocks(n, rows, hidden)
        blocks = -base if (mesh_index // n) % 2 else base
        mine = (
            torch.from_numpy(blocks[mesh_index % n]).to(torch.bfloat16).to(_RANK.device)
        )
        faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
        try:
            out = op(mine, _RANK, _DP_LANE).to(torch.float32).cpu().numpy()
        finally:
            faulthandler.cancel_dump_traceback_later()
        return all_reduce.selftest_ok(blocks, out)

    def body(block, rank):
        return all_reduce.small_all_reduce(
            block, num_cores=n, axis=EP_AXIS_NAME, rank=rank, form="pairs"
        )

    sharded = jax.shard_map(
        body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
    )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return sharded(jax.device_put(x, sharding), jax.device_put(rank, sharding))

    # pyrefly: ignore[no-matching-overload]
    op = pallas.jax_op(
        "pallas::small_all_reduce_pairs_selftest",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
    )
    op.register_fake(lambda x, rank: torch.empty_like(x))
    blocks = all_reduce.selftest_blocks(n, rows, hidden)
    mine = torch.from_numpy(blocks[mesh_index]).to(torch.bfloat16).to(_RANK.device)
    faulthandler.dump_traceback_later(SELFTEST_TIMEOUT_S, exit=True)
    try:
        out = op(mine, _RANK).to(torch.float32).cpu().numpy()
    finally:
        faulthandler.cancel_dump_traceback_later()
    return all_reduce.selftest_ok(blocks, out)


def _arm_chip_pairs(
    mesh,
    mesh_index: int,
    hidden: int,
    lane_axis: str | None = None,
) -> int:
    """TPU_SMALL_ALL_REDUCE_CHIP_PAIRS: the rows from which blocks take the
    chip-pair two-shot, once the mesh pairs every chip's two cores and the
    form gives every rank the exact sum at the row cap. Collective; raises on
    every rank when any rank fails."""
    pair_rows = envs.TPU_SMALL_ALL_REDUCE_CHIP_PAIRS
    if hidden <= 0 or hidden % (_CORES * LANES):
        raise ValueError(
            f"TPU_SMALL_ALL_REDUCE_CHIP_PAIRS: hidden size {hidden} is not a "
            f"multiple of {_CORES} cores x {LANES} lanes"
        )
    places = _chip_places(mesh, mesh_index)
    if lane_axis is not None:
        lanes = int(mesh.shape[lane_axis])
        for d in range(lanes):
            check_chip_pairs(places[d * _CORES : (d + 1) * _CORES])
    else:
        check_chip_pairs(places)
    rows = max_rows()
    lane_kw = {"lane_axis": lane_axis} if lane_axis is not None else {}
    ok = _selftest_pairs(mesh, mesh_index, rows, hidden, **lane_kw)
    seen = _gather(dict(mesh_index=mesh_index, ok=ok))
    if not all(s["ok"] for s in seen):
        raise RuntimeError(
            "small all-reduce: the chip-pair self-test at "
            f"{rows} x {hidden} failed (per rank): {seen}"
        )
    ids = [int(d.id) for d in mesh.devices.flat]
    logger.info(
        "Small all-reduce by chip pairs from %d rows; self-test at %d x %d "
        "passed; pairs (mesh indices: device ids @ chip coords): %s",
        pair_rows,
        rows,
        hidden,
        "; ".join(
            f"{i},{i + 1}: {ids[i]},{ids[i + 1]} @ {places[i][0]}"
            for i in range(0, len(ids), 2)
        ),
    )
    return pair_rows


def _resolve_dp_tp_mesh(
    mesh,
    mesh_index: int,
    dp_size: int,
    tp_size: int,
    tp_ranks: tuple[int, ...],
):
    """Build the 2-D ``(dp_lane, d)`` mesh when ``ep_group.ranks`` reshaped
    ``(dp_size, tp_size)`` matches ``get_tp_group().ranks`` on every DP replica
    and aligns with the mesh's device rows, else ``None``."""
    seen = sorted(
        _gather(dict(mesh_index=mesh_index, tp_ranks=tp_ranks)),
        key=lambda s: s["mesh_index"],
    )
    expected_indices = list(range(dp_size * tp_size))
    if [s["mesh_index"] for s in seen] != expected_indices:
        logger.warning(
            "TPU_SMALL_ALL_REDUCE_DP_TP: mesh indices %s are not 0..%d; "
            "keeping 1-D EP mesh",
            [s["mesh_index"] for s in seen],
            dp_size * tp_size - 1,
        )
        return None
    ep_rows = [_MESH_RANKS[d * tp_size : (d + 1) * tp_size] for d in range(dp_size)]
    for d in range(dp_size):
        row = seen[d * tp_size : (d + 1) * tp_size]
        if any(s["tp_ranks"] != ep_rows[d] for s in row):
            logger.warning(
                "TPU_SMALL_ALL_REDUCE_DP_TP: row %d TP groups %s do not match "
                "contiguous EP slice %s; keeping 1-D EP mesh",
                d,
                [s["tp_ranks"] for s in row],
                ep_rows[d],
            )
            return None
    return jax.sharding.Mesh(
        mesh.devices.reshape(dp_size, tp_size),
        (DP_LANE_AXIS_NAME, EP_AXIS_NAME),
    )


def prebuild(hidden_size: int = 0) -> None:
    """Build the ops and this core's rank tensor, outside any traced region:
    the mesh comes from a collective. A no-op unless TPU_SMALL_ALL_REDUCE.
    hidden_size is the model's, the width of the chip-pair self-test."""
    global _AR_OP, _AR_SIZED_OP, _RS_OP, _RANK, _TP_RANK, _DP_LANE
    global _CORES, _MESH_RANKS, _TP_GROUP_RANKS, _DP_COMBINE
    global _AR_VALID_OP, _VALID_TILE_ROWS, _MM_AR_OP, _UV_MM_AR_OP
    global _UV_SCALED_MM_AR_OP, _PAIR_ROWS
    global _AR_F32_OP, _AG_F32_OP, _AG_PAIR_F32_OP, _AG_BF16_COLS_OP, _TP_ALL_REDUCE
    global _TOPP_SEARCH_MESH
    if not envs.TPU_SMALL_ALL_REDUCE or _AR_OP is not None:
        return
    mesh = build_ep_mesh()
    if mesh is None and not envs.is_set("TPU_SMALL_ALL_REDUCE"):
        # On by default; without an EP mesh every all-reduce stays on XLA's.
        logger.info_once("Small collectives off: no expert-parallel mesh.")
        return
    if mesh is None:
        raise NotImplementedError(
            "TPU_SMALL_ALL_REDUCE=1 builds its kernels over the expert-parallel "
            "mesh, and this deployment has no expert-parallel group (a dense "
            "model or one core). Unset TPU_SMALL_ALL_REDUCE."
        )
    from vllm.distributed.parallel_state import get_dp_group, get_tp_group

    _TP_RANK = None
    _DP_LANE = None
    _TP_GROUP_RANKS = ()
    _PAIR_ROWS = 0

    ep_cores = mesh.shape[EP_AXIS_NAME]
    ep_group = get_ep_group()
    assert ep_group is not None  # build_ep_mesh() returned a mesh over it
    _MESH_RANKS = tuple(int(r) for r in ep_group.ranks)
    mesh_index = ep_mesh_index()
    assert mesh_index is not None

    dp_ranks = tuple(int(r) for r in get_dp_group().ranks)
    tp_ranks = tuple(int(r) for r in get_tp_group().ranks)
    dp_size, tp_size = len(dp_ranks), len(tp_ranks)
    # The mesh is rank-ordered (ep_mesh.build_ep_mesh), so when the DP group
    # is the mesh, DP rank r's rows go to mesh core r.
    _DP_COMBINE = dp_ranks == _MESH_RANKS
    tp_all_reduce = tp_ranks == _MESH_RANKS
    ar_mesh = mesh
    lane_axis: str | None = None

    if (
        not tp_all_reduce
        and envs.TPU_SMALL_ALL_REDUCE_DP_TP
        and dp_size > 1
        and tp_size > 1
        and ep_cores == dp_size * tp_size
    ):
        tp_mesh = _resolve_dp_tp_mesh(mesh, mesh_index, dp_size, tp_size, tp_ranks)
        if tp_mesh is not None:
            ar_mesh = tp_mesh
            lane_axis = DP_LANE_AXIS_NAME
            _CORES = tp_size
            _TP_GROUP_RANKS = tp_ranks
            _TP_RANK = torch.tensor(
                [mesh_index % tp_size], dtype=torch.int32, device="tpu"
            )
            _DP_LANE = torch.tensor(
                [mesh_index // tp_size], dtype=torch.int32, device="tpu"
            )
            _RANK = _TP_RANK
            tp_all_reduce = True

    if lane_axis is None:
        _CORES = ep_cores
        _RANK = torch.tensor([mesh_index], dtype=torch.int32, device="tpu")

    lane_kw = {"lane_axis": lane_axis} if lane_axis is not None else {}
    if envs.TPU_SMALL_ALL_REDUCE_CHIP_PAIRS:
        _PAIR_ROWS = _arm_chip_pairs(ar_mesh, mesh_index, hidden_size, **lane_kw)
    _AR_OP = _build_all_reduce(ar_mesh, pair_rows=_PAIR_ROWS, **lane_kw)
    _TP_ALL_REDUCE = tp_all_reduce
    if tp_all_reduce and type(ar_mesh).__name__ == "Mesh":
        _AR_F32_OP = _build_f32_all_reduce(ar_mesh, **lane_kw)
        _AG_F32_OP = _build_f32_all_gather(ar_mesh, **lane_kw)
        if lane_axis is None:
            _TOPP_SEARCH_MESH = ar_mesh
        _AG_PAIR_F32_OP = _build_f32_pair_all_gather(ar_mesh, **lane_kw)
        _AG_BF16_COLS_OP = _build_bf16_cols_all_gather(
            ar_mesh, pair_rows=_PAIR_ROWS, **lane_kw
        )
    if envs.TPU_SMALL_ALL_REDUCE_DRAFT:
        _AR_SIZED_OP = _build_all_reduce(
            ar_mesh, psum_above=max_rows(), pair_rows=_PAIR_ROWS, **lane_kw
        )
    if lane_axis is None:
        _RS_OP = _build_reduce_scatter(mesh)
    if envs.TPU_SMALL_ALL_REDUCE_VALID_ROWS:
        from jax.experimental.pallas import tpu as pltpu

        info = pltpu.get_tpu_info()
        _VALID_TILE_ROWS = int(info.get_sublane_tiling(jax.numpy.bfloat16))
        _AR_VALID_OP = _build_valid_rows_all_reduce(
            ar_mesh, _VALID_TILE_ROWS, **lane_kw
        )
    oproj_wire = (envs.TPU_FUSED_OPROJ_AR_WIRE or "bf16").lower()
    oproj_fast_pairs = bool(envs.TPU_FUSED_OPROJ_AR_FAST_PAIRS)
    raw_oneshot_max_m = os.getenv("TPU_FUSED_OPROJ_AR_ONESHOT_PAIRS_MAX_M", "0").strip()
    oneshot_max_m = max(0, int(raw_oneshot_max_m)) if raw_oneshot_max_m else 0
    oproj_oneshot_pairs_max_m = oneshot_max_m if _PAIR_ROWS > 0 else 0
    fused_pair_rows = (
        _PAIR_ROWS
        if (
            _PAIR_ROWS > 0
            and (envs.TPU_FUSED_OPROJ_AR_CHIP_PAIRS or oproj_wire != "bf16")
        )
        else 0
    )
    if envs.TPU_FUSED_OPROJ_AR and tp_all_reduce:
        _MM_AR_OP = _build_matmul_all_reduce(
            ar_mesh,
            envs.TPU_FUSED_OPROJ_AR_WAVES,
            fused_max_rows(),
            pair_rows=fused_pair_rows,
            ag_pair_rows=_PAIR_ROWS,
            wire=oproj_wire,
            fast_pairs=oproj_fast_pairs,
            oneshot_pairs_max_m=oproj_oneshot_pairs_max_m,
            **lane_kw,
        )
        if envs.TPU_FUSED_UV_OPROJ:
            _UV_MM_AR_OP = _build_uv_matmul_all_reduce(
                ar_mesh,
                envs.TPU_FUSED_OPROJ_AR_WAVES,
                fused_max_rows(),
                pair_rows=fused_pair_rows,
                ag_pair_rows=_PAIR_ROWS,
                wire=oproj_wire,
                fast_pairs=oproj_fast_pairs,
                oneshot_pairs_max_m=oproj_oneshot_pairs_max_m,
                **lane_kw,
            )
            _UV_SCALED_MM_AR_OP = _build_uv_matmul_all_reduce(
                ar_mesh,
                envs.TPU_FUSED_OPROJ_AR_WAVES,
                fused_max_rows(),
                scaled=True,
                pair_rows=fused_pair_rows,
                ag_pair_rows=_PAIR_ROWS,
                wire=oproj_wire,
                fast_pairs=oproj_fast_pairs,
                oneshot_pairs_max_m=oproj_oneshot_pairs_max_m,
                **lane_kw,
            )
    logger.info(
        "Small collectives armed | cores=%d | dp_lanes=%d | max_rows=%d | "
        "combine_max_rows=%d | one_shot_max_bytes=%d | tp_all_reduce=%s | "
        "dp_combine=%s | outside_warmup=%s | valid_rows=%s | fused_oproj_ar=%s | "
        "chip_pairs=%s",
        _CORES,
        dp_size if lane_axis is not None else 1,
        max_rows(),
        COMBINE_MAX_ROWS,
        all_reduce.ONE_SHOT_MAX_BYTES,
        tp_all_reduce,
        _DP_COMBINE,
        "kernel to max_rows, psum above (MTP drafter)"
        if _AR_SIZED_OP is not None
        else "vLLM's collectives (MTP drafter, eager)",
        f"fold into {_VALID_TILE_ROWS}-row tiles (needs the token-padding mask)"
        if _AR_VALID_OP is not None
        else "off",
        _MM_AR_OP is not None,
        f"from {_PAIR_ROWS} rows" if _PAIR_ROWS else "off",
    )


def _rank_args() -> tuple[torch.Tensor, ...]:
    assert _RANK is not None
    return (_RANK,) if _DP_LANE is None else (_RANK, _DP_LANE)


def _fits(x: torch.Tensor, width_multiple: int, in_warmup: bool = True) -> bool:
    """Static checks: whether this call site can take a kernel at all."""
    return (
        torch.compiler.is_compiling()
        and shape_variants.in_warmup() == in_warmup
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] % width_multiple == 0
    )


def _padding_mask() -> torch.Tensor | None:
    """The token-padding mask the valid-rows all-reduce reads, or None."""
    if _AR_VALID_OP is None or token_padding._padding_state is None:
        return None
    return token_padding._padding_state.local_padding_mask


def retain(out: torch.Tensor) -> torch.Tensor:
    """``out`` plus a zero read from the rank buffer (and, when armed, the DP
    lane buffer and the padding mask), for a token-count branch that skips the
    kernel while its other side calls it: the warmup hands a bucket over only
    between traces that lift the same buffers. A read whose result is dead
    would be eliminated, so the zero rides on ``out``."""
    if _RANK is None or not shape_variants.in_warmup():
        return out
    value = _RANK[0].to(out.dtype)
    if _DP_LANE is not None:
        value = value + _DP_LANE[0].to(out.dtype)
    mask = _padding_mask()
    if mask is not None:
        value = value + mask[0].to(out.dtype)
    return out + (value - value)


def _valid_rows(rows: int, mask: torch.Tensor) -> torch.Tensor:
    """int32 [1], the valid rows of this block: the mask marks rows
    [n_valid, padded) as padding, the same on every TP rank."""
    padding = mask[:rows].to(torch.int32).sum()
    return (rows - padding).reshape(1).to(torch.int32)


def _small_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """A block of at most max_rows rows inside the warmup: the valid-rows
    all-reduce when armed and the block has a fold path and is below the
    chip-pair rows, else the kernel _AR_OP picks (with the mask read, so every
    bucket lifts the same buffers)."""
    assert _AR_OP is not None, "init_small_all_reduce builds the ops first"
    mask = _padding_mask()
    if mask is None:
        return _AR_OP(x, *_rank_args())
    rows, hidden = x.shape
    # The cap rule (envs.bucket_gate_edge): `rows >= _PAIR_ROWS` with the
    # caller's `rows <= max_rows()` would pin the traced token count when the
    # pair rows are the row cap (64 and 64: ConstraintViolationError).
    pairs = _PAIR_ROWS > 0 and rows > envs.bucket_gate_edge(_PAIR_ROWS)
    if (
        not pairs
        and all_reduce.fold_geometry(rows, hidden, _CORES, _VALID_TILE_ROWS) is not None
    ):
        assert _AR_VALID_OP is not None
        return _AR_VALID_OP(x, _valid_rows(rows, mask), *_rank_args())
    return _AR_OP(retain(x), *_rank_args())


def all_reduce_or(x: torch.Tensor, ranks, fallback) -> torch.Tensor:
    """The sum of ``x`` over the group ``ranks``: the kernel for a small block
    when the group matches the armed all-reduce group, ``fallback(x)`` otherwise."""
    target_ranks = _TP_GROUP_RANKS or _MESH_RANKS
    if _AR_OP is None or tuple(ranks) != target_ranks:
        return fallback(x)
    if _AR_SIZED_OP is not None and _fits(x, _CORES * LANES, in_warmup=False):
        # A trace outside the warmup: the op picks kernel or psum per bucket.
        return _AR_SIZED_OP(x, *_rank_args())
    if not _fits(x, _CORES * LANES):
        return fallback(x)
    if x.shape[0] <= max_rows():
        return _small_all_reduce(x)
    if envs.TPU_FUSED_ADD_RMSNORM:
        # The zero rides on the all-reduce INPUT, where XLA fuses it into the
        # producer's epilogue (sum of zeros is zero). On the output it cannot
        # fuse into the Pallas RMSNorm that reads it, and costs a full pass
        # (plus a relayout to the kernel's operand tiling).
        return fallback(retain(x))
    return retain(fallback(x))


def small_all_reduce_f32_or(x: torch.Tensor, fallback) -> torch.Tensor:
    """One-shot VMEM Pallas all-reduce of a small float32 tensor over TP,
    falling back to ``fallback(x)`` when unarmed, eager, CPU, or too large."""
    if (
        _AR_F32_OP is None
        or not _TP_ALL_REDUCE
        or not torch.compiler.is_compiling()
        or x.dtype != torch.float32
        or x.device.type == "cpu"
    ):
        return fallback(x)
    numel = x.numel()
    if numel == 0 or numel > MAX_F32_SMALL_ELEMS:
        return fallback(x)
    tile = 8 * LANES
    padded = ((numel + tile - 1) // tile) * tile
    rows = padded // LANES
    flat = x.reshape(-1)
    if padded > numel:
        flat = torch.nn.functional.pad(flat, (0, padded - numel))
    out = _AR_F32_OP(flat.view(rows, LANES), *_rank_args())
    return out.reshape(-1)[:numel].view(x.shape)


def prebuild_topp_search(radix_bits: int, low_skip_bits: int) -> None:
    """Register the fused top-p search op of a radix schedule, outside any
    traced region; a no-op unless the f32 TP collectives are armed."""
    key = (radix_bits, low_skip_bits)
    if _TOPP_SEARCH_MESH is None or key in _TOPP_SEARCH_OPS:
        return
    _TOPP_SEARCH_OPS[key] = _build_f32_topp_search(_TOPP_SEARCH_MESH, *key)


def topp_threshold_search(
    probs: torch.Tensor, top_p: torch.Tensor, radix_bits: int, low_skip_bits: int
) -> torch.Tensor | None:
    """The fused top-p threshold search of this TP group (one kernel for every
    radix round), or None when its op is not registered or the search does
    not fit it (`vp_spec_verify_pallas.topp_search_fits`)."""
    from vllm_torchtpu.kernels.vp_spec_verify_pallas import topp_search_fits

    op = _TOPP_SEARCH_OPS.get((radix_bits, low_skip_bits))
    if (
        op is None
        or not torch.compiler.is_compiling()
        or probs.dtype != torch.float32
        or not topp_search_fits(
            probs.shape[0], probs.shape[1], radix_bits, low_skip_bits
        )
    ):
        return None
    return op(probs, top_p.to(torch.float32), *_rank_args())


def small_all_gather_f32_or(x: torch.Tensor, tp_size: int, fallback) -> torch.Tensor:
    """One-shot VMEM Pallas all-gather of a small float32 tensor along dim 0
    over TP (matching ``tensor_model_parallel_all_gather(x, dim=0)``),
    falling back to ``fallback(x)`` when unarmed, eager, CPU, or too large."""
    if (
        _AG_F32_OP is None
        or not _TP_ALL_REDUCE
        or _CORES != tp_size
        or not torch.compiler.is_compiling()
        or x.dtype != torch.float32
        or x.device.type == "cpu"
    ):
        return fallback(x)
    numel = x.numel()
    if numel == 0 or numel > MAX_F32_SMALL_ELEMS:
        return fallback(x)
    tile = 8 * LANES
    padded = ((numel + tile - 1) // tile) * tile
    rows = padded // LANES
    flat = x.reshape(-1)
    if padded > numel:
        flat = torch.nn.functional.pad(flat, (0, padded - numel))
    gathered = _AG_F32_OP(flat.view(rows, LANES), *_rank_args())
    gathered = gathered.view(tp_size, padded)[:, :numel]
    return gathered.reshape(tp_size * x.shape[0], *x.shape[1:])


def small_all_gather_pair_f32_armed(tp_size: int) -> bool:
    """Whether symbolic-row-safe f32 pair VMEM all-gather is armed for `tp_size`."""
    return _AG_PAIR_F32_OP is not None and _TP_ALL_REDUCE and _CORES == tp_size


def small_all_gather_pair_f32_or(
    pair: torch.Tensor, tp_size: int, fallback
) -> torch.Tensor:
    """All-gather `[rows, 2]` f32 -> `[tp_size, rows, 2]` f32 through
    `_AG_PAIR_F32_OP` (symbolic-row-safe inside MTP drafter graphs), falling
    back to `fallback(pair)` when unarmed, eager, CPU, or non-2D/f32."""
    if (
        not small_all_gather_pair_f32_armed(tp_size)
        or not torch.compiler.is_compiling()
        or pair.dim() != 2
        or pair.dtype != torch.float32
        or pair.device.type == "cpu"
    ):
        return fallback(pair)
    return _AG_PAIR_F32_OP(pair, *_rank_args())


def small_all_gather_bf16_cols_or(
    local: torch.Tensor, tp_size: int, fallback
) -> torch.Tensor:
    """Column all-gather `[rows, cols]` bf16 -> `[rows, tp_size * cols]` bf16
    through `_AG_BF16_COLS_OP` (symbolic-row-safe inside MTP drafter graphs),
    falling back to `fallback(local)` when unarmed, eager, CPU, or unsupported."""
    if (
        _AG_BF16_COLS_OP is None
        or not _TP_ALL_REDUCE
        or _CORES != tp_size
        or not torch.compiler.is_compiling()
        or local.dim() != 2
        or local.dtype != torch.bfloat16
        or local.device.type == "cpu"
        or local.shape[1] % LANES != 0
    ):
        return fallback(local)
    return _AG_BF16_COLS_OP(local, *_rank_args())


def dp_combine_or(x: torch.Tensor, fallback) -> torch.Tensor:
    """The DP MoE combine of ``x`` ([dp * rows, hidden], block r for DP rank
    r): the kernel for a small block when the DP group is the mesh,
    ``fallback(x)`` otherwise."""
    if _RS_OP is None or not _DP_COMBINE or not _fits(x, LANES):
        return fallback(x)
    if x.shape[0] <= _CORES * COMBINE_MAX_ROWS:
        return _RS_OP(x, _RANK)
    return retain(fallback(x))


def _fused_layer_weights(layer):
    """(w [k, n] fp8, w_s [n] f32) when ``layer`` is a per-channel FP8 layer on the
    weight-streaming kernel with the kernel's own weight (no padded copy, no
    prequant slot, no bias) whose output is all-reduced over the TP group; else None."""
    if (
        getattr(layer, FP8_PALLAS_N_ATTR, None) is None
        or getattr(layer, FP8_PALLAS_WEIGHT, None) is not None
        or getattr(layer, KEEP_VLLM_LAYOUT_ATTR, False)
        or getattr(layer, PREQUANT_ATTR, None) is not None
        or getattr(layer, "bias", None) is not None
        or not getattr(layer, "reduce_results", False)
        or getattr(layer, "tp_size", 1) != _CORES
    ):
        return None
    w, w_s = layer.weight, getattr(layer, "weight_scale", None)
    if w is None or w_s is None or w.dim() != 2 or w_s.dim() != 1:
        return None
    if w.dtype != torch.float8_e4m3fn or w_s.shape[0] != w.shape[1]:
        return None
    return w, w_s


def row_parallel_or(x: torch.Tensor, layer) -> torch.Tensor:
    """``layer(x)[0]`` for a row-parallel layer: the fused FP8 matmul + all-reduce
    kernel for a decode block it supports (TPU_FUSED_OPROJ_AR), the layer's own
    matmul and all-reduce otherwise. Both sides read the rank buffer (and the
    padding mask), so the warmup's two traces lift the same buffers."""
    if _MM_AR_OP is not None and _fits(x, LANES):
        weights = _fused_layer_weights(layer)
        if weights is not None:
            w, w_s = weights
            rows, k = x.shape
            if k == w.shape[0] and fp8_oproj_all_reduce.supports(
                rows, k, w.shape[1], _CORES, fused_max_rows(), fused_limit_m()
            ):
                return _MM_AR_OP(retain(x), w, w_s, *_rank_args())
    return layer(x)[0]


def _uv_weight(attn_layer):
    """`(W_UV [heads, latent, v], W_UV_scale | None)` when supported, else None."""
    w_uv = getattr(attn_layer, "W_UV", None)
    if w_uv is None or w_uv.dim() != 3:
        return None
    w_uv_s = getattr(attn_layer, "W_UV_scale", None)
    if w_uv_s is None:
        if w_uv.dtype != torch.bfloat16:
            return None
        return w_uv, None
    heads, _, v = w_uv.shape
    if (
        w_uv.dtype not in (torch.float8_e4m3fn, torch.bfloat16)
        or w_uv_s.dtype not in (torch.bfloat16, torch.float32)
        or tuple(w_uv_s.shape) not in ((heads, v), (heads, 1, v))
    ):
        return None
    return w_uv, w_uv_s


def uv_oproj_fits(rows, attn_layer, layer) -> bool:
    """Whether a decode block of ``rows`` takes W_UV + o_proj + all-reduce in one
    kernel (TPU_FUSED_UV_OPROJ): a warmup trace (or an MtpFusedLoop trace whose
    compile_sizes are all guaranteed <= min(fused_max_rows(), fused_limit_m())),
    the fused o_proj kernel's weights, a supported W_UV (+ optional W_UV_scale)
    and a supported block. Static at trace time, so the attention op is told
    before it runs whether to return the latent."""
    in_loop = _IN_MTP_FUSED_LOOP
    if not (torch.compiler.is_compiling() and (shape_variants.in_warmup() or in_loop)):
        return False
    weights = _fused_layer_weights(layer)
    uv_weights = _uv_weight(attn_layer)
    if weights is None or uv_weights is None:
        return False
    w_uv, w_uv_s = uv_weights
    op_ready = (
        _UV_MM_AR_OP is not None if w_uv_s is None else _UV_SCALED_MM_AR_OP is not None
    )
    if not op_ready:
        return False
    w, _ = weights
    heads, latent, _ = w_uv.shape
    check_rows = 1 if in_loop else rows
    return fp8_oproj_all_reduce.supports_uv(
        check_rows,
        heads,
        latent,
        w.shape[0],
        w.shape[1],
        _CORES,
        fused_max_rows(),
        fused_limit_m(),
    )


def uv_row_parallel(x_lat: torch.Tensor, attn_layer, layer) -> torch.Tensor:
    """``layer(bmm(x_lat, W_UV))[0]`` in one kernel, for a block ``uv_oproj_fits``
    passed; the latent rows [rows, heads * latent] come from the attention op."""
    weights = _fused_layer_weights(layer)
    uv_weights = _uv_weight(attn_layer)
    assert weights is not None and uv_weights is not None
    w, w_s = weights
    w_uv, w_uv_s = uv_weights
    if w_uv_s is None:
        assert _UV_MM_AR_OP is not None
        return _UV_MM_AR_OP(retain(x_lat), w_uv, w, w_s, *_rank_args())
    assert _UV_SCALED_MM_AR_OP is not None
    return _UV_SCALED_MM_AR_OP(retain(x_lat), w_uv, w_uv_s, w, w_s, *_rank_args())
