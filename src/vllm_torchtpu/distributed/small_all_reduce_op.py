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
"""Opt-in torch custom op for the 16-core TPU v7x Pallas small all-reduce.

Armed once per process from ``install_model_all_reduce`` when
``TPU_SMALL_ALL_REDUCE_MAX_ROWS > 0``. Every rank agrees on arming so no rank
blocks alone on a collective.
"""

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import shape_variants
from vllm_torchtpu.distributed.chip_topology import ChipTopology, get_chip_topology
from vllm_torchtpu.distributed.ep_mesh import (
    EP_AXIS_NAME,
    build_ep_mesh,
    ep_mesh_index,
    get_ep_group,
)
from vllm_torchtpu.distributed.hier_reduce_scatter import _agreed_reason
from vllm_torchtpu.kernels.collectives import small_all_reduce as ar
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::small_all_reduce"
_SUPPORTED_CORES = 16
_CORES_PER_CHIP = 2
_SUPPORTED_CHIPS = _SUPPORTED_CORES // _CORES_PER_CHIP


class _Armed(NamedTuple):
    op: Any
    rank: torch.Tensor
    num_cores: int
    ranks: tuple[int, ...]
    max_rows: int


_armed: _Armed | None = None
_refused: str | None = None


def is_enabled() -> bool:
    """Return whether ``TPU_SMALL_ALL_REDUCE_MAX_ROWS`` enables the op."""
    return envs.TPU_SMALL_ALL_REDUCE_MAX_ROWS > 0


def reset() -> None:
    """Clear cached op state on communicator teardown."""
    global _armed, _refused
    _armed = None
    _refused = None


def _chip_version() -> Any:
    from jax.experimental.pallas import tpu as pltpu

    return pltpu.get_tpu_info().chip_version


def _unsupported_world_reason() -> str | None:
    import torch.distributed as dist
    from jax.experimental.pallas import tpu as pltpu
    from vllm.distributed.parallel_state import get_tp_group

    ep_group = get_ep_group()
    if ep_group is None:
        return "expert parallelism is off"
    if int(ep_group.world_size) != _SUPPORTED_CORES:
        return f"requires {_SUPPORTED_CORES} EP cores, got {ep_group.world_size}"
    if int(ep_group.world_size) != int(dist.get_world_size()):
        return "EP group does not span the full torch.distributed world"
    if list(get_tp_group().ranks) != list(ep_group.ranks):
        return "TP group ranks differ from EP group ranks"
    topology = get_chip_topology()
    if topology is None:
        return "chip topology is unknown"
    if (
        topology.num_chips != _SUPPORTED_CHIPS
        or topology.cores_per_chip != _CORES_PER_CHIP
    ):
        return (
            f"requires {_SUPPORTED_CHIPS} chips x {_CORES_PER_CHIP} cores, "
            f"got {topology.num_chips} x {topology.cores_per_chip}"
        )
    chip = _chip_version()
    if chip != pltpu.ChipVersion.TPU_7X:
        return f"requires TPU v7x, got {chip}"
    return None


def _unpaired_mesh_reason(mesh: Any, topology: ChipTopology) -> str | None:
    """Verify adjacent mesh indices ``(2k, 2k + 1)`` share a physical chip."""
    # Check pairing rather than ascending device IDs so rank-ordered EP meshes
    # under DCP > 1 (e.g. [0, 1, 4, 5, 6, 7, 2, 3, ...]) remain eligible.
    ids = [int(d.id) for d in mesh.devices.flat]
    chip_pairs = {tuple(chip) for chip in topology.chips}
    for i in range(0, len(ids), _CORES_PER_CHIP):
        if tuple(sorted(ids[i : i + _CORES_PER_CHIP])) not in chip_pairs:
            return f"adjacent EP mesh devices do not share a chip: {ids}"
    return None


def _build_all_reduce(mesh: Any, max_rows: int) -> Any:
    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    num_cores = int(mesh.shape[EP_AXIS_NAME])
    x_spec = P(EP_AXIS_NAME, None)
    rank_spec = P(EP_AXIS_NAME)

    def body(block: jax.Array, rank: jax.Array) -> jax.Array:
        if block.shape[0] > max_rows:
            return jax.lax.psum(block, axis_name=EP_AXIS_NAME)
        return ar.small_all_reduce(block, rank, num_cores=num_cores, axis=EP_AXIS_NAME)

    def fn(x: jax.Array, rank: jax.Array) -> jax.Array:
        return jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(x_spec, rank_spec),
            out_specs=x_spec,
            check_vma=False,
        )(x, rank)

    op = pallas.jax_op(
        OP_NAME,
        fn,
        mesh=mesh,
        input_partition_specs=(x_spec, rank_spec),
        output_partition_specs=(x_spec,),
    )
    op.register_fake(lambda x, rank: torch.empty_like(x))
    return op


def prebuild() -> bool:
    """Arm the small all-reduce op once per process outside Dynamo.

    Returns:
        True if the op is armed, False if disabled or unsupported.
    """
    global _armed, _refused
    max_rows = envs.TPU_SMALL_ALL_REDUCE_MAX_ROWS
    if _armed is not None or _refused is not None or max_rows <= 0:
        return _armed is not None

    reason = _agreed_reason(_unsupported_world_reason())
    mesh = mesh_index = ep_group = None
    if reason is None:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        mesh_index = ep_mesh_index()
        ep_group = get_ep_group()
        topology = get_chip_topology()
        if mesh is None or mesh_index is None or ep_group is None or topology is None:
            reason = "EP mesh is unavailable"
        else:
            reason = _unpaired_mesh_reason(mesh, topology)
    if reason is not None:
        _refused = reason
        logger.warning_once(
            "TPU_SMALL_ALL_REDUCE_MAX_ROWS=%d skipped; keeping XLA all-reduce: %s.",
            max_rows,
            reason,
        )
        return False
    assert mesh is not None and mesh_index is not None and ep_group is not None

    num_cores = int(mesh.shape[EP_AXIS_NAME])
    rank = torch.tensor([mesh_index], dtype=torch.int32, device="tpu")
    _armed = _Armed(
        op=_build_all_reduce(mesh, max_rows),
        rank=rank,
        num_cores=num_cores,
        ranks=tuple(int(r) for r in ep_group.ranks),
        max_rows=max_rows,
    )
    logger.info_once(
        "Armed %s: cores=%d max_rows=%d one_shot_max_bytes=%d.",
        OP_NAME,
        num_cores,
        max_rows,
        ar.ONE_SHOT_MAX_BYTES,
    )
    return True


def _retain_rank(x: torch.Tensor, rank: torch.Tensor) -> torch.Tensor:
    """Keep the rank tensor lifted across shape-variant traces.

    Applied to the all-reduce's input, where the zero add fuses into the op
    that produces it; on the output of a large SparseCore all-reduce it was a
    separate pass over the whole tensor.
    """
    value = rank[0].to(x.dtype)
    return x + (value - value)


def all_reduce_or(
    x: torch.Tensor,
    ranks: Sequence[int],
    fallback: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Run ``small_all_reduce`` when eligible, otherwise ``fallback(x)``.

    Leading dimensions fold into rows, so a stacked ``[k, tokens, hidden]``
    all-reduce counts ``k * tokens`` rows against ``max_rows``.
    """
    armed = _armed
    if armed is None or tuple(ranks) != armed.ranks:
        return fallback(x)
    if not (
        torch.compiler.is_compiling()
        and shape_variants.aot_cache_tag() is not None
        and x.dim() >= 2
        and x.dtype == torch.bfloat16
        and x.shape[-1] > 0
        and x.shape[-1] % (armed.num_cores * ar.LANES) == 0
    ):
        return fallback(x)
    rows = x.numel() // x.shape[-1]
    if rows <= 0:
        return fallback(x)
    if rows <= armed.max_rows:
        return armed.op(x.flatten(0, -2), armed.rank).view(x.shape)
    return fallback(_retain_rank(x, armed.rank))
