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
"""Arms the EP MoE combine's reduce-scatter on the hierrs_tc kernels.

`TPUModelRunner.load_model` arms it once per process; every rank must make
the same decision. The op runs on the EP mesh, which must be in ascending
device id (so not `MOE_FUSED_EP_SORTED_GATHER`'s rank order on tpu7x), because
the kernel takes its neighbour chips from the mesh order.
`group.reduce_scatter` hands rank r the r-th row block, so mesh index i
receives the block of the rank there (`ep_rank_order`). A MoE that dispatched
in device-id order (`moe_device_order`) gets an op that hands mesh index i the
i-th block. Kernel selection lives in `kernels/collectives/hierrs_tc/dispatch.py`.
"""

from typing import Any, NamedTuple

import torch

import vllm_torchtpu.envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

OP_NAME = "pallas::hier_reduce_scatter"


class _Armed(NamedTuple):
    op: Any
    ranks: tuple[int, ...]
    fp8_comm: bool = False
    # FP8 scaled per row (no static scale; 16 devices only).
    fp8_row_scale: bool = False
    # The op for row blocks in device-id order, when the MoE dispatches so.
    device_order_op: Any = None


_ARMED: _Armed | None = None
# Why arming refused, once it has; arming runs at most once per process.
_REFUSED: str | None = None


def _chip_version() -> Any:
    """The chip the accelerator type names, or None when it names none."""
    from vllm_torchtpu.tpu_info import get_tpu_type, parse_chip_version

    try:
        return parse_chip_version(get_tpu_type() or "")
    except ValueError:
        return None


def _unsupported_world_reason(draft_model: bool) -> str | None:
    import torch.distributed as dist
    from vllm.distributed.parallel_state import get_dp_group

    from vllm_torchtpu.distributed.ep_mesh import ep_device_ids, get_ep_group
    from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
        supports_chip_topology,
        supports_num_devices,
    )

    if draft_model:
        # The draft graph is traced once for every bucket, and whether a call
        # is eligible depends on its row count.
        return "a draft model (MTP) is configured"
    ep = get_ep_group()
    if ep is None:
        return "expert parallelism is off"
    if not supports_num_devices(int(ep.world_size)):
        return f"the kernel does not support an EP group of {ep.world_size}"
    if int(ep.world_size) != int(dist.get_world_size()):
        return "the EP group does not span the whole torch.distributed world"
    if list(get_dp_group().ranks) != list(ep.ranks):
        return "the DP group's ranks differ from the EP group's"
    # Decided from the device ids torch_tpu assigns the EP ranks and from the
    # accelerator type, never from JAX's device list, which depends on how the
    # process reached the TPU: a deviceless compile and the run must decide
    # alike, or they trace different programs. The ids first: they are a
    # collective, so every rank gathers them before any check that may differ.
    world = int(ep.world_size)
    device_ids = ep_device_ids()
    from jax.experimental.pallas import tpu as pltpu

    chip = _chip_version()
    if chip != pltpu.ChipVersion.TPU_7X:
        # The VMEM limits and the kernel selection are measured on tpu7x.
        return f"the kernel is tuned for tpu7x, not {chip}"
    if device_ids is None or sorted(device_ids) != list(range(world)):
        return f"the EP group's device ids are not 0..{world - 1}: {device_ids}"
    # Devices 0..N-1 of a tpu7x slice, in the id order the kernels take their
    # neighbour chips from; measured on whole 2x2x1 and 2x2x2 slices only.
    cores = int(chip.num_physical_tensor_cores_per_chip)
    chips = world // cores
    if not supports_chip_topology(chips, cores):
        return f"the kernel needs 4 or 8 chips of 2 TensorCores, not {chips} of {cores}"
    return None


def _unordered_mesh_reason(mesh: Any) -> str | None:
    ids = [int(d.id) for d in mesh.devices.flat]
    if ids != sorted(ids):
        return f"the EP mesh is not in ascending device id: {ids}"
    return None


def _build_op(
    mesh: Any,
    order: tuple[int, ...],
    axis_name: str,
    *,
    fp8_comm: bool = False,
    fp8_static_scale: float | None = None,
    op_name: str = OP_NAME,
) -> Any:
    import jax
    from jax.sharding import PartitionSpec as P
    from torch.tpu import pallas

    from vllm_torchtpu.kernels.collectives.hierrs_tc.dispatch import (
        make_reduce_scatter_fn,
    )

    reduce_scatter = make_reduce_scatter_fn(
        mesh,
        order,
        axis_name=axis_name,
        fp8_comm=fp8_comm,
        fp8_static_scale=fp8_static_scale,
    )

    # torch_tpu reads the operand types from these annotations.
    def fn(x: jax.Array) -> jax.Array:
        return reduce_scatter(x)

    spec = P(axis_name, None)
    op = pallas.jax_op(
        op_name,
        fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=(spec,),
    )
    num_devices = len(order)
    # vLLM traces with a dynamic token dimension.
    op.register_fake(lambda x: x.new_empty((x.shape[0] // num_devices, x.shape[1])))
    return op


def _gather_reasons(reason: str | None) -> list[str | None]:
    """Every rank's refusal reason, over the world's CPU group."""
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size() == 1:
        return [reason]
    from vllm.distributed.parallel_state import get_world_group

    seen: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(seen, reason, group=get_world_group().cpu_group)
    return seen


def _agreed_reason(reason: str | None) -> str | None:
    """Refuse on every rank if one refuses, so no rank waits on the others in
    build_ep_mesh or in the kernel."""
    seen = _gather_reasons(reason)
    refused = {r: why for r, why in enumerate(seen) if why is not None}
    if not refused:
        return None
    if len(refused) == len(seen) and len(set(refused.values())) == 1:
        return seen[0]
    return f"ranks disagree: {refused}"


def prebuild_hier_reduce_scatter(draft_model: bool = False) -> bool:
    """Returns whether the op is armed. Call once on every rank, outside Dynamo:
    it runs collectives."""
    global _ARMED, _REFUSED
    if _ARMED is not None or _REFUSED is not None or envs.TPU_MOE_EP_HIER_RS == "off":
        return _ARMED is not None
    fp8 = envs.TPU_MOE_EP_HIER_RS == "fp8"
    scale = envs.TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE
    if scale is not None and scale <= 0:
        raise ValueError(
            f"TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE must be a positive number, got "
            f"{scale}."
        )

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        build_ep_mesh,
        ep_rank_order,
        get_ep_group,
    )

    reason = _agreed_reason(_unsupported_world_reason(draft_model))
    mesh = order = ep = None
    if reason is None:
        mesh = build_ep_mesh(axis_name=EP_AXIS_NAME)
        order = ep_rank_order()
        ep = get_ep_group()
        assert mesh is not None and order is not None and ep is not None
        # build_ep_mesh gives every rank the same mesh, so they decide alike.
        reason = _unordered_mesh_reason(mesh)
    if reason is None and fp8 and scale is None and len(order) != 16:
        raise ValueError(
            "TPU_MOE_EP_HIER_RS=fp8 needs TPU_MOE_EP_HIER_RS_FP8_STATIC_SCALE on "
            f"{len(order)} devices: only the 16-device kernel scales each row "
            "itself. See docs/reference/env_vars.md for how to choose it."
        )
    if reason is not None:
        _REFUSED = reason
        logger.warning_once(
            "TPU_MOE_EP_HIER_RS=%s is set, but the MoE combine keeps the group's "
            "reduce-scatter: %s.",
            envs.TPU_MOE_EP_HIER_RS,
            reason,
        )
        return False
    assert mesh is not None and order is not None and ep is not None

    wire = dict(fp8_comm=fp8, fp8_static_scale=scale if fp8 else None)
    op = _build_op(mesh, order, EP_AXIS_NAME, **wire)
    from vllm_torchtpu.distributed import moe_device_order

    device_order_op = None
    if moe_device_order.arm_device_order_dispatch():
        # The mesh is in ascending device id, as the dispatch is.
        device_order_op = _build_op(
            mesh,
            tuple(range(len(order))),
            EP_AXIS_NAME,
            op_name=f"{OP_NAME}_device_order",
            **wire,
        )
    _ARMED = _Armed(
        op=op,
        ranks=tuple(int(r) for r in ep.ranks),
        fp8_comm=fp8,
        fp8_row_scale=fp8 and scale is None,
        device_order_op=device_order_op,
    )
    fp8_scaling = f", static scale {scale}" if scale is not None else ", scale per row"
    logger.info_once(
        "MoE combine reduce-scatter runs on hierrs_tc: %d devices, ici_dtype=%s%s, "
        "rank at each mesh index=%s.%s",
        len(order),
        envs.TPU_MOE_EP_HIER_RS,
        fp8_scaling if fp8 else "",
        order,
        " Layers the fused EP kernel serves combine inside it instead."
        if envs.USE_MOE_FUSED_EP_KERNEL
        else "",
    )
    return True


@torch.compiler.assume_constant_result
def _log_fallback(reason: str) -> None:
    """Trace-time log; takes no symbolic values."""
    logger.warning_once(
        "TPU_MOE_EP_HIER_RS: a MoE combine keeps the group's reduce-scatter: %s.",
        reason,
    )


def _ineligible_reason(
    num_devices: int,
    x: torch.Tensor,
    *,
    fp8_comm: bool = False,
    fp8_row_scale: bool = False,
) -> str | None:
    if x.dim() != 2:
        return f"the input has {x.dim()} dims, not 2"
    return _ineligible_shape_reason(
        num_devices,
        x.shape[0],
        x.shape[1],
        x.dtype,
        fp8_comm=fp8_comm,
        fp8_row_scale=fp8_row_scale,
    )


def _ineligible_shape_reason(
    num_devices: int,
    rows: int,
    hidden: int,
    dtype: torch.dtype,
    *,
    fp8_comm: bool = False,
    fp8_row_scale: bool = False,
) -> str | None:
    from vllm_torchtpu.kernels.collectives.hierrs_tc.dispatch import fp8_min_bytes
    from vllm_torchtpu.kernels.collectives.hierrs_tc.wrapper import (
        is_supported_by_hierrs_tc,
        supports_hidden,
    )

    if dtype != torch.bfloat16:
        return f"the input is {dtype}, not bfloat16"
    hidden = int(hidden)
    if not supports_hidden(num_devices, hidden):
        return f"hidden size {hidden} does not split over {num_devices} devices"
    # Only inspect the row count for fp8_min_bytes when hidden fits BF16 but not
    # FP8, avoiding an extra Dynamo guard on rows for normal hidden sizes.
    if (
        fp8_comm
        and not supports_hidden(
            num_devices, hidden, fp8_comm=True, row_scale=fp8_row_scale
        )
        and rows * hidden * dtype.itemsize >= fp8_min_bytes(num_devices)
    ):
        return (
            f"hidden size {hidden} exceeds the FP8 VMEM budget on {num_devices} devices"
        )
    if not is_supported_by_hierrs_tc(num_devices, rows, hidden):
        if num_devices == 16:
            return (
                "the row count must be a positive multiple of 128 "
                "(8+ rows per device, 8-row aligned) for 16 devices"
            )
        return f"the row count does not give {num_devices} devices 8 rows or more each"
    return None


def _armed_op(group: Any) -> Any | None:
    """The hierrs_tc op for `group`'s row blocks, or None when not armed for
    it."""
    from vllm_torchtpu.distributed.moe_device_order import device_ordered

    armed = _ARMED
    if armed is None or tuple(int(r) for r in group.ranks) != armed.ranks:
        return None
    return armed.device_order_op if device_ordered(group) else armed.op


def splits_moe_combine(
    group: Any, rows: int, parts: int, hidden: int, dtype: torch.dtype
) -> bool:
    """Whether `moe_combine_reduce_scatter` of a [rows, hidden] input over
    `group`, and of each of its `parts` row slices, runs on hierrs_tc with
    the same kernel and wire dtype, so every row is reduced as in the whole."""
    from vllm_torchtpu.kernels.collectives.hierrs_tc.dispatch import (
        fp8_min_bytes,
        uses_stream,
    )

    armed = _ARMED
    if _armed_op(group) is None:
        return False
    assert armed is not None
    num_devices = len(armed.ranks)
    part_rows = rows // parts

    def route(n: int) -> tuple[str, str] | None:
        if _ineligible_shape_reason(
            num_devices,
            n,
            hidden,
            dtype,
            fp8_comm=armed.fp8_comm,
            fp8_row_scale=armed.fp8_row_scale,
        ):
            return None
        # Branches, not the bare tests: under a symbolic row count those are
        # SymBools, which sympy cannot compare (no Eq of two relations).
        fp8 = armed.fp8_comm and n * hidden * dtype.itemsize >= fp8_min_bytes(
            num_devices
        )
        wire = "fp8" if fp8 else "bf16"
        stream = num_devices == 16 or uses_stream(n, hidden, dtype.itemsize)
        kernel = "stream" if stream else "micro_batched"
        return wire, kernel

    whole = route(rows)
    return whole is not None and rows % parts == 0 and route(part_rows) == whole


def moe_combine_reduce_scatter(group: Any, x: torch.Tensor) -> torch.Tensor:
    """`group.reduce_scatter(x, dim=0)`, on hierrs_tc when armed and eligible."""
    armed = _ARMED
    op = _armed_op(group)
    if op is not None:
        assert armed is not None
        reason = _ineligible_reason(
            len(armed.ranks),
            x,
            fp8_comm=armed.fp8_comm,
            fp8_row_scale=armed.fp8_row_scale,
        )
        if reason is None:
            return op(x)
        _log_fallback(reason)
    return group.reduce_scatter(x, dim=0)
