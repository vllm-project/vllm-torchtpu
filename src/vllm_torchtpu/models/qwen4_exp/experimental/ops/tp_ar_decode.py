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
"""Decode TP8 all-reduce of [rows, hidden] bf16 as one Pallas call (H8).

With ``VLLM_TPU_DECODE_TP_AR=h8`` (bf16 pair-sum wire) or ``=h8x`` (f32 wire),
the attention output all-reduces of the Qwen3.8 decode forward
(``sequence_parallel.reduce`` on the replicated path and
``Qwen4ExpQSA.forward_with_indices(reduce=True)``) call one Pallas kernel per
rank over the EP mesh. Inside the op the row count is static: rows that H8 does
not take (not a multiple of 16, or above ``h8.MAX_ROWS``, 256) use ``lax.psum``
in the same program.

When unset or empty (the default), ``arm`` returns False, ``_ARMED`` stays None,
``use_kernel`` is False, and callers keep ``tensor_model_parallel_all_reduce``.
Fail-closed: a set flag that cannot arm raises at load rather than silently
serving stock.
"""

from __future__ import annotations

from typing import Any

import torch

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.qwen4_exp.experimental.collectives.tp8_ar_decode_fn import (  # noqa: F401
    ENV,
    MODES,
    N_MEMBERS,
    PAD16_ENV,
    VMEM_ENV,
    compile_factors,
    fast_ag,
    global_fn,
    max_rows,
    mode,
    pad16,
    pairs_from_device_ids,
    vmem_io,
)

logger = init_logger(__name__)

# (op, hidden) once armed; None means every call takes the stock XLA all-reduce.
_ARMED: tuple[Any, int] | None = None


def _check_same_on_every_rank(signature: tuple, group) -> None:
    gathered: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(gathered, signature, group=group.cpu_group)
    if any(g != gathered[0] for g in gathered):
        raise RuntimeError(
            f"{ENV}: TP ranks disagree on the decode all-reduce arming: "
            f"{sorted(set(map(str, gathered)))}"
        )


def arm(model_runner: Any = None) -> bool:
    """Build the op once after load (every rank calls it).

    Returns True when armed; False only when the flag is off. A set flag that
    cannot arm raises.
    """
    global _ARMED
    m = mode()
    if not m:
        return False
    rows_cap = max_rows()
    pad = pad16()
    use_vmem = vmem_io()
    use_fast_ag = fast_ag()
    from jax.experimental.pallas import (
        tpu as pltpu,  # noqa: F401  (import check before any op is built)
    )
    from jax.sharding import PartitionSpec
    from torch_tpu._internal.pallas import jax_op
    from vllm.distributed import get_tp_group

    from vllm_torchtpu.distributed.ep_mesh import (
        EP_AXIS_NAME,
        _ep_mesh_order,
        build_ep_mesh,
        ep_device_ids,
        get_ep_group,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.kernels.closure_op_name import (
        closure_op_name,
    )

    tp = get_tp_group()
    ep = get_ep_group()
    why = []
    if int(tp.world_size) != N_MEMBERS:
        why.append(f"TP world {tp.world_size} != {N_MEMBERS}")
    if ep is None:
        why.append("EP is off (the op runs over the EP mesh)")
    elif sorted(int(r) for r in ep.ranks) != sorted(int(r) for r in tp.ranks):
        why.append(f"EP ranks {tuple(ep.ranks)} are not the TP ranks {tuple(tp.ranks)}")
    mesh = None
    if not why:
        mesh = build_ep_mesh()
        if mesh is None or mesh.shape[EP_AXIS_NAME] != N_MEMBERS:
            why.append(f"EP mesh {None if mesh is None else dict(mesh.shape)}")
    if why:
        raise RuntimeError(
            f"{ENV}={m} set but the decode TP all-reduce kernel cannot arm: "
            f"{'; '.join(why)}"
        )
    # Mesh order as build_ep_mesh decides it (devices may be abstract).
    unordered = ep_device_ids()
    device_ids = tuple(int(unordered[e]) for e in _ep_mesh_order(unordered))
    seen = tuple(getattr(d, "id", None) for d in mesh.devices.flat)
    if all(i is not None for i in seen) and tuple(int(i) for i in seen) != device_ids:
        raise RuntimeError(
            f"{ENV}: EP mesh device ids {seen} != the EP mesh order {device_ids}"
        )
    pairs = pairs_from_device_ids(device_ids)
    wire = MODES[m]
    signature = (
        (m, wire, rows_cap, pad, True, True, pairs, device_ids)
        if use_fast_ag
        else (m, wire, rows_cap, pad, True, pairs, device_ids)
        if use_vmem
        else (m, wire, rows_cap, pad, pairs, device_ids)
    )
    _check_same_on_every_rank(signature, tp)
    spec = PartitionSpec(EP_AXIS_NAME)
    fn = global_fn(
        mesh,
        axis=EP_AXIS_NAME,
        pairs=pairs,
        wire=wire,
        max_rows_=rows_cap,
        pad16_=pad,
        vmem_io_=use_vmem,
        fast_ag_=use_fast_ag,
    )
    op_key = (
        (mesh, pairs, wire, rows_cap, pad, True, True)
        if use_fast_ag
        else (mesh, pairs, wire, rows_cap, pad, True)
        if use_vmem
        else (mesh, pairs, wire, rows_cap, pad)
    )
    op_suffix = closure_op_name("q38_tp_ar_decode", op_key)
    name = f"qwen4_exp::{op_suffix}"
    # pyrefly: ignore[no-matching-overload]
    op = jax_op(
        f"qwen4_exp::{op_suffix}",
        fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )

    def _fake(x):
        return torch.empty_like(x)

    op.register_fake(_fake)
    hidden = _hidden_size(model_runner)
    _ARMED = (op, hidden)
    logger.info(
        "Decode TP all-reduce ARMED: %s=%s (H8, wire %s, vmem_io=%d), "
        "rows %% 16 == 0 and <= %d take the kernel (%s=%d), others XLA psum; "
        "hidden %d; mesh device ids %s; pairs %s; op %s",
        ENV,
        m,
        wire,
        int(use_vmem),
        rows_cap,
        PAD16_ENV,
        int(pad),
        hidden,
        device_ids,
        pairs,
        name,
    )
    return True


def _hidden_size(model_runner: Any) -> int:
    from vllm_torchtpu.models.qwen4_exp.experimental.collectives import (
        tp8_hier_all_reduce as h8,
    )

    cfg = getattr(getattr(model_runner, "model_config", None), "hf_text_config", None)
    hidden = int(getattr(cfg, "hidden_size", 0) or 0)
    if hidden <= 0:
        raise RuntimeError(f"{ENV}: no hidden_size on the runner's model config")
    h8.shard_table(hidden)  # raises for a hidden H8 cannot split
    return hidden


def use_kernel(x: torch.Tensor) -> bool:
    """True when the armed kernel takes ``x`` (bf16 [rows, hidden]).

    Static per graph (flag, rank, dtype, hidden); row count is decided inside
    the op. False whenever the flag is off.
    """
    armed = _ARMED
    return (
        armed is not None
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and int(x.shape[-1]) == armed[1]
    )


def kernel_all_reduce(x: torch.Tensor) -> torch.Tensor:
    """The armed op on ``x`` (callers check ``use_kernel`` first)."""
    # No logging or Python state here: this runs inside Dynamo's traced forward.
    return _ARMED[0](x)  # type: ignore[index]
