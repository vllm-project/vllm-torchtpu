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
"""Small TP all-reduces through the Pallas kernel in
``kernels/experimental/small_collectives``.

With TPU_SMALL_ALL_REDUCE_MAX_ROWS > 0, ``prebuild`` builds the op over the
expert-parallel mesh at model load. The device communicator then hands a 2-D
bf16 block of at most that many rows to the kernel and anything else to vLLM's
collective.

The choice reads the token count, so it is taken only in a trace that the
backbone warmup forks per token bucket (``compilation.shape_variants``). Any
other trace -- the MTP drafter, eager mode, the profiling run -- keeps vLLM's
collective. Both sides of the fork lift the same rank buffer, as the warmup
requires to hand a bucket's executable from one trace to the other.
"""

import jax
import torch
from jax.sharding import PartitionSpec
from torch_tpu._internal.pallas import jax_op

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    get_ep_group,
)
from vllm_torchtpu.kernels.experimental.small_collectives import all_reduce
from vllm_torchtpu.kernels.experimental.small_collectives.common import LANES
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_AR_OP = None
# The expert-parallel mesh that _AR_OP, _RANK and _MESH_RANKS were built for.
_MESH = None
# This core's mesh index as an int32 [1] device tensor: the kernel takes it as
# data (see small_collectives/common.py).
_RANK = None
_MESH_RANKS: tuple[int, ...] = ()
# One op per mesh. torch registers an op name only once per process, so a
# mesh that comes back after another one reuses its op.
_OPS: dict = {}


def _build_all_reduce(mesh):
    n = mesh.shape[EP_AXIS_NAME]
    spec = PartitionSpec(EP_AXIS_NAME)
    # The device ids in mesh order make the name unique per mesh, for example
    # "pallas::small_all_reduce_0_1_4_5_6_7_2_3".
    ids = "_".join(str(int(d.id)) for d in mesh.devices.flat)

    def body(block, rank):
        return all_reduce.small_all_reduce(
            block, num_cores=n, axis=EP_AXIS_NAME, rank=rank
        )

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False
        )(x, rank)

    # Stock jax_op sizes each rank's output from output_partition_specs, so
    # this rank gets its own [rows, hidden] block, not the global array.
    op = jax_op(
        f"pallas::small_all_reduce_{ids}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec, spec),
        output_partition_specs=spec,
    )

    # Replaces the fake that jax_op installs. That fake exports ``fn`` at the
    # operands' concrete shapes, so it rejects the symbolic row dimension of a
    # dynamic trace. The output has the shape of ``x``.
    def fake(x, rank):
        return torch.empty_like(x)

    op.register_fake(fake)
    return op


def prebuild() -> None:
    """Build the op and this core's rank tensor, outside any traced region:
    the mesh comes from a collective. A no-op while
    TPU_SMALL_ALL_REDUCE_MAX_ROWS is 0.

    The op is built again when the expert-parallel mesh changes, for example
    when a second model in the same process turns on DCP, which puts the mesh
    in rank order instead of device-id order."""
    global _AR_OP, _MESH, _RANK, _MESH_RANKS
    if not envs.TPU_SMALL_ALL_REDUCE_MAX_ROWS:
        return
    mesh = build_ep_mesh()
    if _AR_OP is not None and mesh is _MESH:
        return
    if mesh is None:
        raise NotImplementedError(
            "TPU_SMALL_ALL_REDUCE_MAX_ROWS builds its kernel over the "
            "expert-parallel mesh, and this deployment has no expert-parallel "
            "group (a dense model or one core). Set it to 0."
        )
    from vllm.distributed.parallel_state import get_tp_group

    ep_group = get_ep_group()
    assert ep_group is not None  # build_ep_mesh() returned a mesh over it
    _MESH_RANKS = tuple(int(r) for r in ep_group.ranks)
    _RANK = torch.tensor([ep_mesh_index()], dtype=torch.int32, device="tpu")
    if mesh not in _OPS:
        _OPS[mesh] = _build_all_reduce(mesh)
    _AR_OP = _OPS[mesh]
    _MESH = mesh
    tp_all_reduce = tuple(int(r) for r in get_tp_group().ranks) == _MESH_RANKS
    if not tp_all_reduce:
        logger.warning_once(
            "TPU_SMALL_ALL_REDUCE_MAX_ROWS=%d has no effect: the kernel runs "
            "over the expert-parallel group, and the TP group is not that "
            "group, so every TP all-reduce keeps vLLM's all-reduce.",
            envs.TPU_SMALL_ALL_REDUCE_MAX_ROWS,
        )
        return
    logger.info(
        "Small all-reduce armed | cores=%d | max_rows=%d | tp_all_reduce=%s "
        "| backbone warmup traces only; the MTP drafter and eager steps keep "
        "vLLM's all-reduce",
        mesh.shape[EP_AXIS_NAME],
        envs.TPU_SMALL_ALL_REDUCE_MAX_ROWS,
        tp_all_reduce,
    )


def _fits(x: torch.Tensor) -> bool:
    """Static checks: whether this call site can take the kernel at all.

    The width needs to be a whole number of lane tiles only. The kernel's
    ``form_for`` sends a width that two-shot cannot split over the cores to
    one-shot or to XLA's all-reduce."""
    return (
        torch.compiler.is_compiling()
        and shape_variants.in_warmup()
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and x.shape[1] % LANES == 0
    )


def retain(out: torch.Tensor) -> torch.Tensor:
    """``out`` plus a zero read from the rank buffer, for a token-count branch
    that skips the kernel while its other side calls it: the warmup hands a
    bucket over only between traces that lift the same buffers. A read whose
    result is dead would be eliminated, so the zero rides on ``out``."""
    if _RANK is None or not shape_variants.in_warmup():
        return out
    value = _RANK[0].to(out.dtype)
    return out + (value - value)


def all_reduce_or(x: torch.Tensor, ranks, fallback) -> torch.Tensor:
    """The sum of ``x`` over the group ``ranks``: the kernel for a small block
    when the group is the mesh, ``fallback(x)`` otherwise."""
    if _AR_OP is None or tuple(ranks) != _MESH_RANKS or not _fits(x):
        return fallback(x)
    if x.shape[0] <= envs.TPU_SMALL_ALL_REDUCE_MAX_ROWS:
        return _AR_OP(x, _RANK)
    return retain(fallback(x))
