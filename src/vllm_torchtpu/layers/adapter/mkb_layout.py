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
"""Load-time stacked layout for the decode megakernel backbone (MKB).

TPU_MINIMAX_M3_MK_BACKBONE: a per-layer weight group whose every consumer is
a Pallas kernel is re-stacked after loading into ONE ``[L, ...]`` tensor, and
the per-layer originals are freed. Consumers then take ``(stack, layer)`` and
read ``ref.at[layer]`` in place (kernels/stacked.py).

Layout rules (levers/megakernel DESIGN.md "Layout rule"):

- never per-layer torch views of a stack: Dynamo lifts each view as its own
  graph input and the program materializes it (viewlift j-e7239e38);
- never a stack and its originals together after the restack;
- the restack copies by a donated ``dynamic_update_slice`` into a
  preallocated stack (never a torch slice ``copy_``), one tensor at a time,
  freeing each original right after its copy, before the KV pool is sized.

A stack lives in this module's registry (one global, lifted once per graph);
each converted module carries ``_mkb_rows[group] = row``. The layer operand of
a stacked kernel is ``layer_id(row)``: an element of one global int32 table,
so all layers share one compiled program and one graph input.
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# group name -> [L, ...] stack.
_STACKS: dict[str, torch.Tensor] = {}
# int32 [max rows]: row ids for the layer operand of stacked kernels.
_LAYER_IDS: torch.Tensor | None = None
_STATS: dict[str, Any] = {"groups": {}, "seconds": 0.0}

ROWS_ATTR = "_mkb_rows"

Put = Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


def stack(group: str) -> torch.Tensor:
    """The ``[L, ...]`` stack of ``group``."""
    return _STACKS[group]


def has(group: str) -> bool:
    return group in _STACKS


def row(module: Any, group: str) -> int | None:
    """The stack row of ``module`` in ``group``, or None when not stacked."""
    rows = getattr(module, ROWS_ATTR, None)
    return None if rows is None else rows.get(group)


def layer_id(r: int) -> torch.Tensor:
    """The int32[1] layer operand for stack row ``r``: a slice of one global
    table, so every layer passes the same graph input."""
    assert _LAYER_IDS is not None, "mkb_layout: no stack was built"
    return _LAYER_IDS[r : r + 1]


def stats() -> dict[str, Any]:
    return _STATS


# ------------------------------------------------------------------ restack
_PUT_OP = None
_PUT_COMPILED = None


def _put_jax(stack_, piece, idx):
    import jax

    return jax.lax.dynamic_update_index_in_dim(stack_, piece, idx[0], 0)


def _tpu_put(stack_: torch.Tensor, piece: torch.Tensor, r: int) -> torch.Tensor:
    """``stack_[r] = piece`` in place on TPU: a donated dynamic_update_slice,
    written back with ``copy_`` inside one compiled program (aliased in place
    by XLA, as in mamba_state_copy_op). The row is a runtime operand, so one
    program per (stack, piece) geometry."""
    global _PUT_OP, _PUT_COMPILED
    if _PUT_OP is None:
        from torch_tpu._internal import pallas

        _PUT_OP = pallas.jax_op("pallas::mkb_restack_put", _put_jax, donate_argnums=(0,))
        _PUT_OP.register_fake(lambda s, p, i: torch.empty_like(s))

        @torch.compile(backend="tpu", fullgraph=True, dynamic=False)
        def _compiled(s: torch.Tensor, p: torch.Tensor, i: torch.Tensor) -> None:
            s.copy_(_PUT_OP(s, p, i))

        _PUT_COMPILED = _compiled
    idx = torch.tensor([r], dtype=torch.int32, device=stack_.device)
    _PUT_COMPILED(stack_, piece, idx)
    return stack_


def _cpu_put(stack_: torch.Tensor, piece: torch.Tensor, r: int) -> torch.Tensor:
    stack_[r].copy_(piece)
    return stack_


def _release_device_memory(device: torch.device, keep: torch.Tensor | None = None) -> None:
    """Materializes pending work (so freed originals are really released)
    and returns the freed blocks to the allocator."""
    gc.collect()
    if device.type == "tpu":
        from vllm_torchtpu.utils import synchronize_tensors

        synchronize_tensors(None if keep is None else [keep])
        torch.accelerator.empty_cache()


def restack(
    group: str,
    holders: Sequence[tuple[Any, str]],
    *,
    put: Put | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Re-stacks ``getattr(module, attr)`` of every holder, in order, into one
    ``[len(holders), ...]`` tensor and frees the originals.

    Each original is copied by ``put`` (on TPU a donated in-place
    dynamic_update_slice) and its attribute deleted right after, so the
    transient is the stack plus the not-yet-copied originals. ``dtype``, when
    given, must equal the originals' dtype (a cast would copy the stack; cast
    the originals at load instead).
    """
    assert group not in _STACKS, f"mkb_layout: group {group!r} restacked twice"
    assert holders, f"mkb_layout: group {group!r} has no layers"
    first = getattr(holders[0][0], holders[0][1])
    shape, dt, dev = tuple(first.shape), first.dtype, first.device
    if dtype is not None and dtype != dt:
        raise ValueError(f"mkb_layout: {group} originals are {dt}, stack wants {dtype}")
    for m, a in holders:
        t = getattr(m, a)
        if tuple(t.shape) != shape or t.dtype != dt or t.device != dev:
            raise ValueError(
                f"mkb_layout: {group} layer {getattr(m, 'layer_name', m)} {a} is "
                f"{list(t.shape)} {t.dtype} {t.device}, first is {list(shape)} {dt} {dev}"
            )
        rows = getattr(m, ROWS_ATTR, None)
        if rows is not None and group in rows:
            raise ValueError(f"mkb_layout: {group} holder listed twice")
    if put is None:
        put = _tpu_put if dev.type == "tpu" else _cpu_put
    t0 = time.monotonic()
    out = torch.empty((len(holders),) + shape, dtype=dt, device=dev)
    del first
    for r, (m, a) in enumerate(holders):
        out = put(out, getattr(m, a), r)
        # Drop the module's reference: Parameter, buffer or plain attribute.
        delattr(m, a)
        rows = m.__dict__.setdefault(ROWS_ATTR, {})
        rows[group] = r
        if dev.type == "tpu":
            # Run this copy now so the original's buffer is freed before the
            # next one: the transient never holds two pending originals.
            _release_device_memory(dev, out)
    _release_device_memory(dev)
    secs = time.monotonic() - t0
    _STACKS[group] = out
    nbytes = out.numel() * out.element_size()
    _STATS["groups"][group] = {"rows": len(holders), "shape": list(out.shape),
                               "dtype": str(dt), "bytes": nbytes, "seconds": secs}
    _STATS["seconds"] += secs
    _ensure_layer_ids(len(holders), dev)
    logger.info("[mkb-layout] restacked %s: %d x %s %s (%.2f GiB) in %.1f s",
                group, len(holders), list(shape), dt, nbytes / 2**30, secs)
    return out


def _ensure_layer_ids(n: int, device: torch.device) -> None:
    global _LAYER_IDS
    if _LAYER_IDS is None or _LAYER_IDS.numel() < n:
        _LAYER_IDS = torch.arange(max(n, 64), dtype=torch.int32, device=device)


def reset() -> None:
    """Tests: forget every stack."""
    global _LAYER_IDS
    _STACKS.clear()
    _LAYER_IDS = None
    _STATS["groups"].clear()
    _STATS["seconds"] = 0.0


# ------------------------------------------------------------ EP experts
# Routed-expert tensors of every MoE layer (EP and Kernel A layers alike: the
# Kernel A layers' EP weights still serve prefill and T > 32).
EP_GROUPS = ("ep_w13", "ep_w2", "ep_w13s", "ep_w2s")
EP_ATTRS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def ep_row(routed: Any) -> int | None:
    return row(routed, EP_GROUPS[0])


def ep_operands(routed: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(w13, w2, w13_scale, w2_scale) of ``routed``: its own tensors, or the
    [L, ...] stacks when restacked (then read at ``layer_id(ep_row(routed))``)."""
    if ep_row(routed) is None:
        return tuple(getattr(routed, a) for a in EP_ATTRS)  # type: ignore[return-value]
    return tuple(_STACKS[g] for g in EP_GROUPS)  # type: ignore[return-value]


def restack_ep(routed_layers: Sequence[Any]) -> None:
    """Restacks the routed experts of ``routed_layers`` (layer order), one
    tensor at a time. Scales must already be f32 (no cast of a stack)."""
    for g, a in zip(EP_GROUPS, EP_ATTRS):
        restack(g, [(m, a) for m in routed_layers])


# --------------------------------------------------------------------- arm
def _routed_layers(model: Any) -> list[Any]:
    """Routed experts of every target MoE decoder layer, in layer order (the
    drafter's layers are not MiniMaxM3DecoderLayer)."""
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    out = []
    for mod in model.modules():
        if isinstance(mod, MiniMaxM3DecoderLayer) and getattr(mod, "is_moe_layer", False):
            out.append(mod.block_sparse_moe.experts.routed_experts)
    return out


def _ep_refusal(routed: Any) -> str | None:
    from vllm_torchtpu.layers.adapter.dense_fp4_dual import dual_operands
    from vllm_torchtpu.layers.adapter.fused_moe_ep import fused_moe_ep_supported
    from vllm_torchtpu.layers.adapter.pipelined_fused_moe import (
        enable_pipelined_collective_and_compute,
    )

    qm = routed.quant_method
    if not hasattr(qm, "_apply_stacked"):
        return f"quant method {type(qm).__name__} has no stacked path"
    if getattr(qm, "_use_adaptive_fused_moe", False):
        return "adaptive fused MoE"
    if fused_moe_ep_supported(qm):
        return "fused EP kernel (USE_MOE_FUSED_EP_KERNEL)"
    if enable_pipelined_collective_and_compute():
        return "pipelined collective MoE"
    if dual_operands(routed) is not None:
        return "dual layout (TPU_MOE_DUAL_LAYOUT_MAX_TOKENS)"
    for a in EP_ATTRS:
        if not isinstance(getattr(routed, a, None), torch.Tensor):
            return f"no {a}"
    for a in EP_ATTRS[2:]:
        if getattr(routed, a).dtype != torch.float32:
            return f"{a} is not f32"
    return None


def _prebuild_ep_ops(routed_layers: Sequence[Any]) -> None:
    """Builds the stacked MoE ops with the keys forward uses (Dynamo cannot
    build a jax_op)."""
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import moe_redundant, moe_tp_dense
    from vllm_torchtpu.layers.adapter.fused_moe import (
        prebuild_fused_moe_kernel,
        prebuild_fused_moe_shared_kernel,
    )

    for routed in routed_layers:
        qm = routed.quant_method
        topk = routed.moe_config.experts_per_token
        act = qm._tpu_activation_str
        use_ep = routed.moe_config.moe_parallel_config.use_ep
        native = moe_redundant.native_experts(routed)
        if moe_tp_dense.active(routed):
            moe_tp_dense.get_op(topk=topk, fs=routed._tpd_fs, activation=act, stacked=True)
        else:
            prebuild_fused_moe_kernel(topk=topk, activation=act, use_ep=use_ep,
                                      native_experts=native, stacked=True)
        if envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE:
            prebuild_fused_moe_shared_kernel(topk=topk, activation=act, use_ep=use_ep,
                                             tp_dense=moe_tp_dense.active(routed),
                                             native_experts=native, stacked=True)


def arm(model: Any) -> None:
    """TPU_MINIMAX_M3_MK_BACKBONE: restack the all-Pallas weight groups of the
    target model. After every load-time weight transform, before Kernel A is
    armed (its op keys on the stacked operands) and before the profile run
    (the KV pool is sized from the HBM freed here)."""
    routed_layers = _routed_layers(model)
    if not routed_layers:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: no MiniMax-M3 MoE layers found")
    reasons = {}
    for routed in routed_layers:
        why = _ep_refusal(routed)
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
    if reasons:
        # One layout for every layer (and rank): refuse rather than mix.
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: EP experts cannot be stacked: {reasons}")
    restack_ep(routed_layers)
    _prebuild_ep_ops(routed_layers)
    total = sum(g["bytes"] for g in _STATS["groups"].values())
    logger.warning("[mkb-layout] TPU_MINIMAX_M3_MK_BACKBONE=1: %d groups restacked (%s), %.2f GiB, %.1f s",
                   len(_STATS["groups"]), ", ".join(_STATS["groups"]), total / 2**30, _STATS["seconds"])
