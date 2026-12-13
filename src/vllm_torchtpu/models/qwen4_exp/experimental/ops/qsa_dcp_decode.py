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
"""VMEM-resident QSA main-KV DCP collective ops over the 8-core EP mesh.

Armed once after model load (alongside ``ops/tp_ar_decode.py``) when
``VLLM_TPU_C128_FAST_COLLECTIVES=1`` and ``VLLM_TPU_QSA_MAIN_KV_DCP`` is 2 or 4
on an 8-rank TP/EP world:

1. ``kernel_qgate_gather``: VMEM 2-chip hierarchical (for DCP=4) or 1-shot
   (for DCP=2) all-gather of ``[tokens, cols]`` bf16 -> ``[size, tokens, cols]``
   bf16 in ``dcp_rank`` order, replacing blocking TensorCore HBM ring
   ``pair_group.all_gather`` in ``_pair_qgate`` across Target and MTP Draft.
2. ``kernel_lse_proj_share``: 1-round VMEM remote-DMA all-gather of ``lse``
   ``[tokens, size * heads]`` f32 fused directly with
   ``dcp_merge_proj_share_step`` in one ``shard_map`` op, eliminating 15
   blocking TensorCore HBM ``pair_group.all_gather(lse)`` collectives per step.

Inside each op the token row count is static per compiled XLA bucket (buckets
above ``MAX_ONESHOT_ROWS`` fall back to ``lax.all_gather`` in the same
``shard_map``), so PyTorch / TorchDynamo never branches on ``tokens`` and adds
zero ``ShapeEnv`` guards.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

import torch
from torch.fx.experimental.symbolic_shapes import (
    has_static_value,
    statically_known_true,
)

from vllm_torchtpu.logger import init_logger

from .. import envs, plan
from ..collectives.qsa_dcp_collectives import (
    LSE_COLLECTIVE_ID,
    MAX_ONESHOT_ROWS,
    N_MEMBERS,
    QGATE_COLLECTIVE_ID,
    dcp_groups_from_ep_tp,
    dcp_lse_gather_proj_share_global_fn,
    dcp_qgate_gather_global_fn,
)

logger = init_logger(__name__)

ENV = "VLLM_TPU_C128_FAST_COLLECTIVES"
MAX_DECODE_ROWS = 256
_DECODE_ROWS_UPPER_EXCLUSIVE = MAX_DECODE_ROWS + 8


@dataclass(frozen=True)
class _ArmedQsaDcp:
    dcp_size: int
    pair_group: Any
    tp_rank_groups: frozenset[tuple[int, ...]]
    groups: tuple[tuple[int, ...], ...]
    chip_pairs: tuple[tuple[tuple[int, int], tuple[int, int]], ...] | None
    device_ids: tuple[int, ...]
    qgate_op: Any
    lse_proj_pm_op: Any
    lse_proj_tm_op: Any


_ARMED: _ArmedQsaDcp | None = None


def enabled() -> bool:
    """True when ``VLLM_TPU_C128_FAST_COLLECTIVES`` is enabled."""
    return bool(envs.VLLM_TPU_C128_FAST_COLLECTIVES)


def armed_dcp_size() -> int:
    """Return the armed ``dcp_size`` (callers verify ``use_*`` first)."""
    assert _ARMED is not None
    return _ARMED.dcp_size


def _configured_dcp_size() -> int:
    return int(plan.value("VLLM_TPU_QSA_MAIN_KV_DCP") or 0)


def compile_factors() -> dict[str, str]:
    """Compile-cache key factors for QSA DCP VMEM collectives; empty when off."""
    if not enabled():
        return {}
    dcp_size = _configured_dcp_size()
    if dcp_size <= 1:
        return {}
    return {
        ENV: "1",
        "qsa_dcp_vmem_size": str(dcp_size),
        "qsa_dcp_vmem_max_rows": str(MAX_ONESHOT_ROWS),
    }


def _check_same_on_every_rank(signature: tuple, group) -> None:
    gathered: list = [None] * int(group.world_size)
    torch.distributed.all_gather_object(gathered, signature, group=group.cpu_group)
    if any(g != gathered[0] for g in gathered):
        raise RuntimeError(
            f"{ENV}: TP ranks disagree on QSA DCP collective arming: "
            f"{sorted(set(map(str, gathered)))}"
        )


def arm(model_runner: Any = None) -> bool:
    """Build the QSA DCP VMEM collective ops once after model load."""
    global _ARMED
    if not enabled():
        _ARMED = None
        return False
    dcp_size = _configured_dcp_size()
    if dcp_size <= 1:
        _ARMED = None
        return False
    from vllm_torchtpu.distributed.pcp import get_pcp_world_size

    if get_pcp_world_size() > 1:
        _ARMED = None
        return False

    from jax.experimental.pallas import (
        tpu as pltpu,  # noqa: F401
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

    from ..attention import main_kv_dcp_group
    from ..kernels.closure_op_name import closure_op_name

    tp = get_tp_group()
    ep = get_ep_group()
    why = []
    if dcp_size not in (2, 4):
        why.append(f"main_kv_dcp {dcp_size} not in (2, 4)")
    if int(tp.world_size) != N_MEMBERS:
        why.append(f"TP world {tp.world_size} != {N_MEMBERS}")
    if ep is None:
        why.append("EP is off (QSA DCP VMEM ops share the EP mesh)")
    elif sorted(int(r) for r in ep.ranks) != sorted(int(r) for r in tp.ranks):
        why.append(
            f"EP ranks {tuple(ep.ranks)} are not the TP ranks {tuple(tp.ranks)}"
        )
    mesh = None
    if not why:
        mesh = build_ep_mesh()
        if mesh is None or mesh.shape[EP_AXIS_NAME] != N_MEMBERS:
            why.append(f"EP mesh {None if mesh is None else dict(mesh.shape)}")
    if why:
        raise RuntimeError(
            f"{ENV}=1 with VLLM_TPU_QSA_MAIN_KV_DCP={dcp_size} cannot arm QSA DCP "
            f"VMEM collectives: {'; '.join(why)}"
        )

    unordered = ep_device_ids()
    assert unordered is not None and ep is not None and mesh is not None
    order = _ep_mesh_order(unordered)
    device_ids = tuple(int(unordered[e]) for e in order)
    seen = tuple(getattr(d, "id", None) for d in mesh.devices.flat)
    if all(i is not None for i in seen) and tuple(int(i) for i in seen) != device_ids:
        raise RuntimeError(
            f"{ENV}: EP mesh device ids {seen} != EP mesh order {device_ids}"
        )

    ep_ranks = tuple(int(r) for r in ep.ranks)
    tp_ranks = tuple(int(r) for r in tp.ranks)
    groups, chip_pairs = dcp_groups_from_ep_tp(
        ep_ranks, tp_ranks, order, device_ids, dcp_size
    )
    tp_rank_groups = frozenset(
        tuple(tp_ranks[g : g + dcp_size]) for g in range(0, N_MEMBERS, dcp_size)
    )
    pair_group = main_kv_dcp_group(dcp_size)
    signature = (
        dcp_size,
        MAX_ONESHOT_ROWS,
        groups,
        chip_pairs,
        device_ids,
    )
    _check_same_on_every_rank(signature, tp)

    spec = PartitionSpec(EP_AXIS_NAME)
    base_key = (mesh, dcp_size, MAX_ONESHOT_ROWS, groups, chip_pairs)

    qgate_fn = dcp_qgate_gather_global_fn(
        mesh,
        axis=EP_AXIS_NAME,
        groups=groups,
        chip_pairs=chip_pairs,
        max_rows=MAX_ONESHOT_ROWS,
        collective_id=QGATE_COLLECTIVE_ID,
    )
    qgate_name = f"qwen4_exp::{closure_op_name('q38_qsa_dcp_qgate_ag', base_key)}"
    # pyrefly: ignore[no-matching-overload]
    qgate_op = jax_op(
        qgate_name,
        qgate_fn,
        mesh=mesh,
        input_partition_specs=(spec,),
        output_partition_specs=spec,
    )

    def _fake_qgate(qgate: torch.Tensor) -> torch.Tensor:
        return qgate.new_empty((dcp_size, qgate.shape[0], qgate.shape[1]))

    qgate_op.register_fake(_fake_qgate)

    lse_fn_pm = dcp_lse_gather_proj_share_global_fn(
        mesh,
        axis=EP_AXIS_NAME,
        groups=groups,
        max_rows=MAX_ONESHOT_ROWS,
        collective_id=LSE_COLLECTIVE_ID,
    )
    pm_name = f"qwen4_exp::{closure_op_name('q38_qsa_dcp_lse_proj_pm', base_key)}"
    # pyrefly: ignore[no-matching-overload]
    lse_proj_pm_op = jax_op(
        pm_name,
        lse_fn_pm,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec),
        output_partition_specs=spec,
    )

    def _fake_lse_pm(
        out: torch.Tensor, lse: torch.Tensor, gate_4d: torch.Tensor
    ) -> torch.Tensor:
        return gate_4d.new_empty(out.shape, dtype=torch.bfloat16)

    lse_proj_pm_op.register_fake(_fake_lse_pm)

    lse_fn_tm = dcp_lse_gather_proj_share_global_fn(
        mesh,
        axis=EP_AXIS_NAME,
        groups=groups,
        max_rows=MAX_ONESHOT_ROWS,
        collective_id=LSE_COLLECTIVE_ID,
    )
    tm_name = f"qwen4_exp::{closure_op_name('q38_qsa_dcp_lse_proj_tm', base_key)}"
    # pyrefly: ignore[no-matching-overload]
    lse_proj_tm_op = jax_op(
        tm_name,
        lse_fn_tm,
        mesh=mesh,
        input_partition_specs=(spec, spec, spec),
        output_partition_specs=spec,
    )

    def _fake_lse_tm(
        out: torch.Tensor, lse: torch.Tensor, gate_3d: torch.Tensor
    ) -> torch.Tensor:
        return gate_3d.new_empty(out.shape, dtype=torch.bfloat16)

    lse_proj_tm_op.register_fake(_fake_lse_tm)

    _ARMED = _ArmedQsaDcp(
        dcp_size=dcp_size,
        pair_group=pair_group,
        tp_rank_groups=tp_rank_groups,
        groups=groups,
        chip_pairs=chip_pairs,
        device_ids=device_ids,
        qgate_op=qgate_op,
        lse_proj_pm_op=lse_proj_pm_op,
        lse_proj_tm_op=lse_proj_tm_op,
    )
    logger.info(
        "QSA DCP VMEM collectives ARMED: %s=1, dcp_size=%d, max_rows=%d, "
        "mesh device ids %s, groups %s, chip_pairs %s, ops (%s, %s)",
        ENV,
        dcp_size,
        MAX_ONESHOT_ROWS,
        device_ids,
        groups,
        chip_pairs,
        qgate_name,
        pm_name,
    )
    return True


def _matches_pair_group(pair_group: Any, armed: _ArmedQsaDcp) -> bool:
    if pair_group is armed.pair_group:
        return True
    ranks = getattr(pair_group, "ranks", None)
    if ranks is not None:
        return tuple(int(r) for r in ranks) in armed.tp_rank_groups
    return False


def _dim_val(d) -> int | None:
    if bool(envs.VLLM_TPU_B128_HC_DECODE_SAFE):
        if not has_static_value(d):
            return None
        return int(d)
    if isinstance(d, torch.SymInt):
        hint = getattr(getattr(d, "node", None), "hint", None)
        if hint is None or isinstance(hint, bool):
            return None
        return int(d)
    return int(d)


def _in_shape_variants_session() -> bool:
    sv = sys.modules.get("vllm_torchtpu.compilation.shape_variants")
    return sv is not None and getattr(sv, "_session", None) is not None


def _decode_rows_ok(tokens) -> bool:
    """Keep >256-row chunked prefill off the shard_map lax.all_gather fallback.

    Single-graph symbolic traces outside ``shape_variants`` (e.g. MTP draft or
    standalone symbolic ``make_fx`` / ``torch.compile``) leave ``tokens``
    untouched so zero ``ShapeEnv`` guards are added there.
    """
    if not bool(envs.VLLM_TPU_B128_HC_DECODE_SAFE):
        return True
    if torch.compiler.is_compiling():
        if not _in_shape_variants_session():
            return True
        return bool(tokens < _DECODE_ROWS_UPPER_EXCLUSIVE)
    if isinstance(tokens, torch.SymInt):
        return True
    rows = int(tokens)
    return 0 < rows <= MAX_DECODE_ROWS


def use_qgate_gather(gather_in: torch.Tensor, pair_group: Any, size: int) -> bool:
    """Per-bucket / eager check for VMEM DCP ``qgate`` all-gather."""
    armed = _ARMED
    if not (
        armed is not None
        and size == armed.dcp_size
        and _matches_pair_group(pair_group, armed)
        and gather_in.dim() == 2
        and gather_in.dtype == torch.bfloat16
        and _decode_rows_ok(gather_in.shape[0])
    ):
        return False
    cols = _dim_val(gather_in.shape[1])
    return cols is not None and cols > 0 and cols % 128 == 0


def kernel_qgate_gather(gather_in: torch.Tensor) -> torch.Tensor:
    """Run armed VMEM DCP ``qgate`` all-gather -> ``[size, tokens, cols]``."""
    return _ARMED.qgate_op(gather_in.contiguous())  # type: ignore[union-attr]


def use_lse_proj_share(
    out: torch.Tensor,
    lse: torch.Tensor,
    qgate_all: torch.Tensor | None,
    pair_group: Any,
) -> bool:
    """Per-bucket / eager check for fused VMEM ``lse_all`` gather + ``proj`` share."""
    armed = _ARMED
    return (
        armed is not None
        and qgate_all is not None
        and _matches_pair_group(pair_group, armed)
        and out.dim() == 3
        and lse.dim() == 2
        and out.dtype == torch.float32
        and lse.dtype == torch.float32
        and qgate_all.dtype == torch.bfloat16
        and qgate_all.dim() in (2, 3, 4)
        and _decode_rows_ok(out.shape[0])
    )


def _dim_eq(dim_val, expected: int) -> bool:
    if bool(envs.VLLM_TPU_B128_HC_DECODE_SAFE):
        return bool(statically_known_true(dim_val == expected))
    if isinstance(dim_val, torch.SymInt):
        hint = getattr(getattr(dim_val, "node", None), "hint", None)
        if hint is None or isinstance(hint, bool) or int(hint) != expected:
            return False
    return int(dim_val) == expected


def kernel_lse_proj_share(
    out: torch.Tensor,
    lse: torch.Tensor,
    qgate_all: torch.Tensor,
    *,
    heads: int,
    head_dim: int,
    gate_sliced: bool = False,
) -> torch.Tensor:
    """Run armed fused VMEM ``lse_all`` gather + ``dcp_merge_proj_share``."""
    armed = _ARMED
    assert armed is not None
    size = armed.dcp_size
    tokens = out.shape[0]
    if qgate_all.dim() == 4:
        if not (
            _dim_eq(qgate_all.shape[0], size)
            and _dim_eq(qgate_all.shape[2], heads)
            and _dim_eq(qgate_all.shape[3], 2 * head_dim)
        ):
            raise ValueError(
                f"4D qgate_all must be [size={size}, T, heads={heads}, "
                f"2*head_dim={2 * head_dim}], got {tuple(qgate_all.shape)} "
                "(4D Q-only tensors lack gate channels)"
            )
        return armed.lse_proj_pm_op(
            out.contiguous(), lse.contiguous(), qgate_all.contiguous()
        )
    if qgate_all.dim() == 3:
        if _dim_eq(qgate_all.shape[0], size) and _dim_eq(
            qgate_all.shape[2], heads * 2 * head_dim
        ):
            gate_4d = qgate_all.reshape(size, tokens, heads, 2 * head_dim)
            return armed.lse_proj_pm_op(
                out.contiguous(), lse.contiguous(), gate_4d.contiguous()
            )
        if _dim_eq(qgate_all.shape[1], size * heads) and (
            _dim_eq(qgate_all.shape[2], head_dim)
            or _dim_eq(qgate_all.shape[2], 2 * head_dim)
        ):
            gate_3d = (
                qgate_all[..., head_dim:]
                if _dim_eq(qgate_all.shape[2], 2 * head_dim) and gate_sliced
                else qgate_all
            )
            return armed.lse_proj_tm_op(
                out.contiguous(), lse.contiguous(), gate_3d.contiguous()
            )
        raise ValueError(
            f"3D qgate_all must be rank-major [size={size}, T, {heads * 2 * head_dim}] "
            f"or token-major [T, {size * heads}, {head_dim}|{2 * head_dim}], "
            f"got {tuple(qgate_all.shape)}"
        )
    if qgate_all.dim() != 2 or not _dim_eq(
        qgate_all.shape[1], size * heads * 2 * head_dim
    ):
        raise ValueError(
            f"2D qgate_all must have width {size * heads * 2 * head_dim}, "
            f"got {tuple(qgate_all.shape)}"
        )
    gate_3d = qgate_all.reshape(tokens, size * heads, 2 * head_dim)
    if gate_sliced:
        gate_3d = gate_3d[..., head_dim:]
    return armed.lse_proj_tm_op(
        out.contiguous(), lse.contiguous(), gate_3d.contiguous()
    )
