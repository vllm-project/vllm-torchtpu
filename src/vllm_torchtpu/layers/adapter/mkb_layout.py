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
a stacked kernel is an int32[1] tensor made at the call site
(``layer_operand``): a graph constant, not a graph input, and a runtime operand
of the kernel, so all layers share one compiled program. Not a slice of one
shared table: a slice runs ahead of the op and moves the table's first use
ahead of the layer's other inputs, which breaks the compile-range input-list
invariant (mega_moe module docstring); not a per-layer buffer either (one more
graph input per layer).
"""

from __future__ import annotations

import gc
import time
from collections.abc import Callable, Sequence
from typing import Any

import jax
import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# group name -> [L, ...] stack.
_STACKS: dict[str, torch.Tensor] = {}
_STATS: dict[str, Any] = {"groups": {}, "seconds": 0.0}

ROWS_ATTR = "_mkb_rows"
# {group: row} of an MKB-only copy (restack copy=True): the module keeps its tensor and gets no ROWS_ATTR row (its XLA
# readers are unchanged); recorded so a later reader of the copy (TPU_MINIMAX_M3_MK_PLANS_STACKS) can find the row
COPY_ROWS_ATTR = "_mkb_copy_rows"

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


def copy_row(module: Any, group: str) -> int | None:
    """The row of ``module`` in the MKB-only copy ``group`` (restack copy=True), or None when not copied there."""
    rows = module.__dict__.get(COPY_ROWS_ATTR)
    return None if rows is None else rows.get(group)


def layer_operand(module: Any) -> torch.Tensor:
    """The int32[1] layer operand (the stack row, shared by the module's groups) of a restacked module, made where
    it is used (a constant in the traced graph)."""
    rows = set(getattr(module, ROWS_ATTR).values())
    assert len(rows) == 1, rows
    dev = next(iter(_STACKS.values())).device
    return torch.full((1,), rows.pop(), dtype=torch.int32, device=dev)


def stats() -> dict[str, Any]:
    return _STATS


# ------------------------------------------------------------------ restack
_PUT_OP = None


def _put_jax(stack_: jax.Array, piece: jax.Array, idx: jax.Array) -> jax.Array:
    # torch_tpu reads the operand types from these annotations (evaluated in this module's globals: jax must be a
    # module-level import here, the module postpones annotations)
    return jax.lax.dynamic_update_index_in_dim(stack_, piece, idx[0], 0)


def put_op():
    """The restack put jax_op (built once; also the load-time gate test's entry: the construction resolves the
    annotations in this module's globals, as on TPU)."""
    global _PUT_OP
    if _PUT_OP is None:
        from torch_tpu._internal import pallas

        _PUT_OP = pallas.jax_op("pallas::mkb_restack_put", _put_jax, donate_argnums=(0,))
        _PUT_OP.register_fake(lambda s, p, i: torch.empty_like(s))
    return _PUT_OP


def _tpu_put(stack_: torch.Tensor, piece: torch.Tensor, r: int) -> torch.Tensor:
    """``stack_[r] = piece`` on TPU: one eager call of the donated
    dynamic_update_slice put (XLA aliases the donated stack to the output: in
    place, peak = stack + piece); the caller rebinds the stack to the result.

    Never written back with ``copy_``: torch_tpu hands a float4 output back as
    float4_e2m1fn_x2 whose copy_ reads 2x the bytes (IndexError at arm), a
    typed stack written through an integer view compiles to a full-stack copy
    (as_strided_inverse), and an integer buffer retyped to float4 enters a
    graph with the integer tiling (a full relayout per consumer). A natively
    typed stack filled this way is none of these (exos j-83daa47f: bitwise,
    peak = stack + one layer, consumed by a compiled Pallas graph without a
    copy)."""
    idx = torch.tensor([r], dtype=torch.int32, device=stack_.device)
    return put_op()(stack_, piece, idx)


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
    copy: bool = False,
    cast: torch.dtype | None = None,
) -> torch.Tensor:
    """Re-stacks ``getattr(module, attr)`` of every holder, in order, into one
    ``[len(holders), ...]`` tensor and frees the originals.

    Each original is copied by ``put`` (on TPU a donated in-place
    dynamic_update_slice) and its attribute deleted right after, so the
    transient is the stack plus the not-yet-copied originals. ``dtype``, when
    given, must equal the originals' dtype (a cast would copy the stack; cast
    the originals at load instead).

    ``copy``: an MKB-only copy (lead-approved small groups, DESIGN.md "Allowed
    MKB-only copies"): the originals stay (their XLA consumers keep reading
    them) and the modules get no row; rows follow ``holders`` order.
    """
    assert group not in _STACKS, f"mkb_layout: group {group!r} restacked twice"
    assert holders, f"mkb_layout: group {group!r} has no layers"
    first = getattr(holders[0][0], holders[0][1])
    shape, dt, dev = tuple(first.shape), first.dtype, first.device
    if dtype is not None and dtype != dt:
        raise ValueError(f"mkb_layout: {group} originals are {dt}, stack wants {dtype}")
    assert cast is None or copy, "mkb_layout: cast only for MKB-only copies (the originals stay)"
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
    # The stack is allocated in the originals' own dtype (float4_e2m1fn_x2 / fp8 included): never an integer
    # buffer retyped later (see _tpu_put).
    out = torch.empty((len(holders),) + shape, dtype=cast or dt, device=dev)
    del first
    for r, (m, a) in enumerate(holders):
        piece = getattr(m, a)
        out = put(out, piece if cast is None else piece.to(cast), r)
        if copy:
            m.__dict__.setdefault(COPY_ROWS_ATTR, {})[group] = r
            continue
        # Drop the module's reference: Parameter, buffer or plain attribute.
        delattr(m, a)
        rows = m.__dict__.setdefault(ROWS_ATTR, {})
        if any(v != r for v in rows.values()):
            raise RuntimeError(f"mkb_layout: {getattr(m, 'layer_name', m)} has row {r} in {group} and rows {rows} "
                               "in other groups (the stacked ops take one row)")
        rows[group] = r
        if dev.type == "tpu":
            # Run this copy now so the original's buffer is freed before the
            # next one: the transient never holds two pending originals.
            _release_device_memory(dev, out)
    _release_device_memory(dev)
    secs = time.monotonic() - t0
    _STACKS[group] = out
    nbytes = out.numel() * out.element_size()
    _STATS["groups"][group] = {"rows": len(holders), "shape": list(out.shape), "dtype": str(dt),
                               "bytes": nbytes, "seconds": secs, "copy": bool(copy)}
    _STATS["seconds"] += secs
    logger.info("[mkb-layout] %s %s: %d x %s %s (%.3f GiB) in %.1f s", "copied" if copy else "restacked",
                group, len(holders), list(shape), dt, nbytes / 2**30, secs)
    return out


def native_alloc(group: str, rows: int, shape: tuple, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """TPU_MOE_TP_DENSE_STACK_NATIVE: preallocate ``group``'s ``[rows, *shape]`` stack (in the pieces' own dtype, as
    restack) and adopt it; the producer fills it row by row with ``native_put``. No original is ever copied."""
    assert group not in _STACKS, f"mkb_layout: group {group!r} adopted twice"
    out = torch.empty((int(rows),) + tuple(shape), dtype=dtype, device=device)
    _STACKS[group] = out
    nbytes = out.numel() * out.element_size()
    _STATS["groups"][group] = {"rows": int(rows), "shape": list(out.shape), "dtype": str(dtype), "bytes": nbytes,
                               "seconds": 0.0, "copy": False, "native": True, "filled": set()}
    logger.info("[mkb-layout] native %s: %d x %s %s (%.3f GiB) allocated", group, rows, list(shape), dtype,
                nbytes / 2**30)
    return out


def native_put(group: str, module: Any, piece: torch.Tensor, r: int) -> None:
    """``stack(group)[r] = piece`` (on TPU the donated put, the registry rebound to its output) and ``module`` gets
    row ``r`` in ``group`` (the stacked readers then take (stack, row); the module keeps no tensor of its own)."""
    st = _STACKS[group]
    if tuple(piece.shape) != tuple(st.shape[1:]) or piece.dtype != st.dtype or piece.device != st.device:
        raise ValueError(f"mkb_layout: native {group} row {r}: {list(piece.shape)} {piece.dtype} {piece.device}, "
                         f"stack rows are {list(st.shape[1:])} {st.dtype} {st.device}")
    if not 0 <= r < st.shape[0]:
        raise ValueError(f"mkb_layout: native {group} row {r} outside [0, {st.shape[0]})")
    filled = _STATS["groups"][group]["filled"]
    if r in filled:
        raise ValueError(f"mkb_layout: native {group} row {r} written twice")
    rows = module.__dict__.setdefault(ROWS_ATTR, {})
    if any(v != r for v in rows.values()):
        raise RuntimeError(f"mkb_layout: {getattr(module, 'layer_name', module)} has row {r} in {group} and rows "
                           f"{rows} in other groups (the stacked ops take one row)")
    put = _tpu_put if st.device.type == "tpu" else _cpu_put
    _STACKS[group] = put(st, piece, r)
    filled.add(r)
    rows[group] = r


def is_native(group: str) -> bool:
    """``group`` was built stack-native (native_alloc), not restacked."""
    return bool(_STATS["groups"].get(group, {}).get("native"))


def native_complete(group: str) -> bool:
    """Every row of a native group was written (False for a group that is not native)."""
    g = _STATS["groups"].get(group, {})
    return bool(g.get("native")) and len(g["filled"]) == g["rows"]


def add_derived(group: str, t: torch.Tensor) -> None:
    """Registers ``t``, a tensor derived from other stacks (an MKB-only copy built after the restack), as ``group``
    so every trace lifts it like the stacks (the MKB anchor walks this registry) and the load summary counts it."""
    _STACKS[group] = t
    _STATS["groups"][group] = {"rows": int(t.shape[0]), "shape": list(t.shape), "dtype": str(t.dtype),
                               "bytes": t.numel() * t.element_size(), "seconds": 0.0, "copy": True}
def reset() -> None:
    """Tests: forget every stack."""
    _STACKS.clear()
    _STATS["groups"].clear()
    _STATS["seconds"] = 0.0
    _STATS.pop("ep_moe_offset", None)
    _STATS.pop("ep_layers", None)


# ------------------------------------------------------------ EP experts
# Routed-expert tensors of every MoE layer (EP and Kernel A layers alike: the
# Kernel A layers' EP weights still serve prefill and T > 32).
EP_GROUPS = ("ep_w13", "ep_w2", "ep_w13s", "ep_w2s")
EP_ATTRS = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")


def ep_row(routed: Any) -> int | None:
    return row(routed, EP_GROUPS[0])


def ep_operands(routed: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(w13, w2, w13_scale, w2_scale) of ``routed``: its own tensors, or the
    [L, ...] stacks when restacked (then read at ``layer_operand(routed)``)."""
    if ep_row(routed) is None:
        return tuple(getattr(routed, a) for a in EP_ATTRS)  # type: ignore[return-value]
    return tuple(_STACKS[g] for g in EP_GROUPS)  # type: ignore[return-value]


def restack_ep(routed_layers: Sequence[Any]) -> None:
    """Restacks the routed experts of ``routed_layers`` (layer order), one
    tensor at a time. Scales keep their dtype (f32, or int32 bf16 pairs; no cast of a stack)."""
    for g, a in zip(EP_GROUPS, EP_ATTRS):
        restack(g, [(m, a) for m in routed_layers])


# ------------------------------------------------------ Kernel A TP-dense copy
# The packed TP slices (moe_tp_dense) of the Kernel A layers, read only by Pallas (Kernel A, the T <= 24
# TP-dense op, MKB). The bf16 router copy stays per-layer: the served XLA router reads it too.
KA_GROUPS = ("ka_tw", "ka_ts")
KA_ATTRS = ("_tpd_w", "_tpd_s")


def ka_row(routed: Any) -> int | None:
    return row(routed, KA_GROUPS[0])


def ka_native_refusals(ka_layers: Sequence[Any]) -> list[str]:
    """TPU_MOE_TP_DENSE_STACK_NATIVE: the ka_tw / ka_ts stacks moe_tp_dense built row by row hold exactly the
    TP-dense layers, every row written, rows in layer order (empty = OK)."""
    out = []
    for g in KA_GROUPS:
        if not native_complete(g):
            gs = _STATS["groups"].get(g, {})
            out.append(f"mkb_layout: native {g}: {len(gs.get('filled', ()))} of {gs.get('rows')} rows written")
    rows = [ka_row(m) for m in ka_layers]
    if rows != list(range(len(ka_layers))) or (KA_GROUPS[0] in _STACKS and _STACKS[KA_GROUPS[0]].shape[0] != len(rows)):
        out.append(f"mkb_layout: native ka rows {rows[:4]}... of {len(rows)} TP-dense layers are not 0..{len(rows) - 1}")
    return out


def restack_ka(ka_layers: Sequence[Any]) -> None:
    """Restacks the TP-dense copies of ``ka_layers`` (layer order). Their rows must equal their EP rows: the
    stacked ops take one layer row for both groups (the Kernel A layers are the first MoE layers)."""
    for g, a in zip(KA_GROUPS, KA_ATTRS):
        restack(g, [(m, a) for m in ka_layers])
    for m in ka_layers:
        if ka_row(m) != ep_row(m):
            raise RuntimeError(f"mkb_layout: {getattr(m, 'layer_name', m)} TP-dense row {ka_row(m)} != EP row "
                               f"{ep_row(m)} (TP-dense layers must be the first MoE layers)")


# ------------------------------------------------------ TP copy (TPU_MOE_EXPERT_LAYOUT=dual)
# The TP slices of every expert (moe_tp_only: wide w13 [E, 2Fs, H] fp4 + [E, 2Fs/128, 1, H] f32, w2 [E, Fs, H] fp4 +
# [E, Fs/128, 1, H] f32), read only by moe_tp_stream v5 (served decode op with the layer operand, the whole-step
# program's ws_moe_tp) at .at[layer, e]. Every MoE layer has one; rows equal the EP rows.
TP_GROUPS = ("tp_w1", "tp_s1", "tp_w2", "tp_s2")
TP_ATTRS = ("_tpo_w1", "_tpo_s1", "_tpo_w2", "_tpo_s2")


def tp_row(routed: Any) -> int | None:
    return row(routed, TP_GROUPS[0])


def tp_operands(routed: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(w1w, s1w, w2, s2) [L, ...] stacks of a restacked TP copy (read at ``layer_operand(routed)``)."""
    assert tp_row(routed) is not None
    return tuple(_STACKS[g] for g in TP_GROUPS)  # type: ignore[return-value]


def restack_tp(routed_layers: Sequence[Any], check_ep: bool = True) -> None:
    """Restacks the TP copies of ``routed_layers`` (every MoE layer, layer order), one group at a time (peak = the
    other copies + one group's stack), after restack_ep: rows must equal the EP rows."""
    for g, a in zip(TP_GROUPS, TP_ATTRS):
        restack(g, [(m, a) for m in routed_layers])
    for m in routed_layers if check_ep else ():
        if tp_row(m) != ep_row(m):
            raise RuntimeError(f"mkb_layout: {getattr(m, 'layer_name', m)} TP row {tp_row(m)} != EP row {ep_row(m)}")


# ------------------------------------------------------ MKB-only EP copies
# Lead-approved small copies (DESIGN.md "Allowed MKB-only copies"): per EP layer (MoE layers without the TP-dense
# copy, layer order, row 0 = first EP layer), originals kept for the XLA router / routing.
EP_COPY_GROUPS = ("ep_gate", "ep_bias", "ep_rx_moves")


def _ws_ep() -> bool:
    from vllm_torchtpu import envs
    from vllm_torchtpu.layers.adapter import moe_tp_only

    return envs.TPU_MINIMAX_M3_MK_BACKBONE_MODE == "ws" and not moe_tp_only.DUAL


def copy_ep(ep_decoder_layers: Sequence[Any], moe_offset: int) -> None:
    holders = {
        "ep_gate": [(ly.block_sparse_moe.gate, "weight") for ly in ep_decoder_layers],
        "ep_bias": [(ly.block_sparse_moe, "e_score_correction_bias") for ly in ep_decoder_layers],
        "ep_rx_moves": [(ly.block_sparse_moe.experts.routed_experts, "_rx_moves") for ly in ep_decoder_layers],
    }
    for g in EP_COPY_GROUPS:
        hs = holders[g]
        if not all(isinstance(getattr(m, a, None), torch.Tensor) for m, a in hs):
            logger.info("[mkb-layout] no %s copy: not every EP layer has it", g)
            continue
        # MODE=ws EP tail: the router gate copy in bf16 (Kernel A's router reads bf16(gate): same bits, half the VMEM)
        restack(g, hs, copy=True, cast=torch.bfloat16 if g == "ep_gate" and _ws_ep() else None)
    _STATS["ep_moe_offset"] = int(moe_offset)
    _STATS["ep_layers"] = len(ep_decoder_layers)


# ------------------------------------------------------ XLA-consumed linears
# TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS (WS8): o_proj / shared-expert e4m3 weight + scale as [L, ...] stacks. The
# restacked buffer keeps the per-layer tiling, so an XLA reader of the static slice S[row] (python int) is
# copy-free, and MKB reads (stack, l). Readers are many (quant apply forms, sp_o_proj, Kernel A, ...): the module's
# class gets ``weight`` / ``weight_scale`` properties returning the slices, so every reader is unchanged.
LINEAR_ATTRS = ("weight", "weight_scale")
_VIEW_CLASSES: dict[tuple[type, str], type] = {}


def _view_class(cls: type, group: str) -> type:
    sub = _VIEW_CLASSES.get((cls, group))
    if sub is None:
        gw, gs = group + "_w", group + "_s"
        sub = type(cls.__name__, (cls,), {
            "__module__": cls.__module__,
            "weight": property(lambda self: _STACKS[gw][self.__dict__[ROWS_ATTR][gw]]),
            "weight_scale": property(lambda self: _STACKS[gs][self.__dict__[ROWS_ATTR][gs]]),
            "_mkb_stacked_linear": group,
        })
        _VIEW_CLASSES[(cls, group)] = sub
    return sub


def restack_linears(group: str, linears: Sequence[Any], copy: bool = False) -> None:
    """Restacks weight / weight_scale of ``linears`` (layer order) into ``<group>_w`` / ``<group>_s`` and gives each
    module static-slice properties in their place. copy (MODE=ws): MKB-only copies, the modules keep their tensors
    (the served XLA readers unchanged: WS8 found stack slices lose XLA's S(1) weight prefetch and qkv's form B
    bits); rows = ``linears`` order."""
    restack(group + "_w", [(m, "weight") for m in linears], copy=copy)
    restack(group + "_s", [(m, "weight_scale") for m in linears], copy=copy)
    if copy:
        return
    for m in linears:
        m.__class__ = _view_class(type(m), group)


XLA_GROUPS = ("oproj", "shared", "qkv")  # qkv: MODE=ws (the program reads row l + 1 for qkvn)


def shared_stacked() -> bool:
    """The shared-expert linears live in the XLA stacks (their modules read rows of them). MODE=ws builds MKB-only
    copies instead (the modules keep their own tensors, no row): False, so Kernel A (a MODE=full extra plan) takes the
    per-layer tensors shared_operands returns."""
    return "sh_gu_w" in _STACKS and not _STATS["groups"].get("sh_gu_w", {}).get("copy", False)


def shared_down_operands(dn: Any) -> tuple:
    """The shared down_proj (weight, scale) for the SHARED_IN_COMBINE TensorCore combine: the whole [L, ...] stacks
    under XLA_STACKS=shared (tc_combine_shared reads the EP layer row in place: a slice ahead of a Pallas op would
    copy the stack), else the layer's tensors."""
    if dn.__dict__.get(ROWS_ATTR, {}).get("sh_dn_w") is None:
        return dn.weight, dn.weight_scale
    return _STACKS["sh_dn_w"], _STACKS["sh_dn_s"]


def shared_operands(gu: Any, dn: Any) -> tuple:
    """Kernel A's shared-expert operands (gate_up weight, scale, down weight, scale): the whole [L, ...] stacks
    under XLA_STACKS=shared (read at the layer row in-kernel), else the layer's tensors."""
    if gu.__dict__.get(ROWS_ATTR, {}).get("sh_gu_w") is None:
        return gu.weight, gu.weight_scale, dn.weight, dn.weight_scale
    return _STACKS["sh_gu_w"], _STACKS["sh_gu_s"], _STACKS["sh_dn_w"], _STACKS["sh_dn_s"]


def _xla_linear_groups(decoder_layers: Sequence[Any], names: Sequence[str]) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for name in names:
        if name == "oproj":
            out["oproj"] = [ly.self_attn.o_proj for ly in decoder_layers]
        elif name == "shared":
            # Rows = MoE-layer index, the EP / Kernel A TP-dense row (arm checks): Kernel A takes the whole stacks
            # and that row (mega_moe shared_stacked), so no slice lands ahead of its op (the compile-range
            # input-list invariant); XLA readers see the static slice.
            moe = [ly for ly in decoder_layers if getattr(ly, "is_moe_layer", False)]
            out["sh_gu"] = [ly.block_sparse_moe.shared_experts.gate_up_proj for ly in moe]
            out["sh_dn"] = [ly.block_sparse_moe.shared_experts.down_proj for ly in moe]
        elif name == "qkv":
            out["qkv"] = [ly.self_attn.qkv_proj for ly in decoder_layers]
        else:
            raise ValueError(f"TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS: unknown group {name!r} (one of {XLA_GROUPS})")
    for g, mods in out.items():
        for m in mods:
            for a in LINEAR_ATTRS:
                if not isinstance(getattr(m, a, None), torch.Tensor):
                    raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS: {g} has no {a}")
    return out


# --------------------------------------------------------------------- arm
def _decoder_layers(model: Any) -> list[Any]:
    """Every target decoder layer, in layer order."""
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    return [mod for mod in model.modules() if isinstance(mod, MiniMaxM3DecoderLayer)]


def _moe_decoder_layers(model: Any) -> list[Any]:
    """Every target MoE decoder layer, in layer order (the drafter's layers are not MiniMaxM3DecoderLayer)."""
    from vllm_torchtpu.models.minimax_m3.model import MiniMaxM3DecoderLayer

    return [mod for mod in model.modules()
            if isinstance(mod, MiniMaxM3DecoderLayer) and getattr(mod, "is_moe_layer", False)]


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
    dts = {getattr(routed, a).dtype for a in EP_ATTRS[2:]}
    # f32, or bf16 pairs (int32 words of fp4 experts, MOE_REQUANTIZE_SCALE_DTYPE=bfloat16): the stacked kernels
    # unpack pairs in-kernel (decode stream / fold) or per row (scale_pairs.unpack_layer, prefill); both scales alike.
    if dts not in ({torch.float32}, {torch.int32}):
        return f"expert scales {sorted(map(str, dts))} are not all f32 or all bf16 pairs (int32)"
    if dts == {torch.int32} and routed.w13_weight.dtype not in (torch.uint8, getattr(torch, "float4_e2m1fn_x2", None)):
        return f"bf16-pair scales with {routed.w13_weight.dtype} experts (fp4 only)"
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
        stacked = ep_row(routed) is not None
        if moe_tp_dense.active(routed):
            moe_tp_dense.get_op(topk=topk, fs=routed._tpd_fs, activation=act,
                                stacked=True if stacked else "ka" if ka_row(routed) is not None else False)
        else:
            prebuild_fused_moe_kernel(topk=topk, activation=act, use_ep=use_ep,
                                      native_experts=native, stacked=stacked)
        if envs.TPU_MINIMAX_M3_SHARED_IN_COMBINE:
            for e4m3_rows in (False, True) if envs.TPU_MOE_SP_E4M3_LHS else (False,):
                # e4m3_rows: the variant SP steps call with the gathered e4m3 rows.
                prebuild_fused_moe_shared_kernel(
                    topk=topk, activation=act, use_ep=use_ep,
                    tp_dense=moe_tp_dense.active(routed), native_experts=native,
                    stacked=stacked, e4m3_rows=e4m3_rows,
                )


def arm(model: Any) -> None:
    """TPU_MINIMAX_M3_MK_BACKBONE: restack the all-Pallas weight groups of the
    target model. After every load-time weight transform, before Kernel A is
    armed (its op keys on the stacked operands) and before the profile run
    (the KV pool is sized from the HBM freed here)."""
    from vllm_torchtpu import envs

    moe_layers = _moe_decoder_layers(model)
    routed_layers = [ly.block_sparse_moe.experts.routed_experts for ly in moe_layers]
    if not routed_layers:
        raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: no MiniMax-M3 MoE layers found")
    # MODE=ws: the program reads the TP stacks; the EP experts stay per layer (prefill, served decode buckets)
    # ws + dual: the program reads the TP stacks, EP stays per layer; ws without dual (EP tail): EP restacked as usual
    from vllm_torchtpu.layers.adapter import moe_tp_only as _mto
    ws_mode = envs.TPU_MINIMAX_M3_MK_BACKBONE_MODE == "ws"
    ws = ws_mode and bool(_mto.DUAL)
    reasons = {}
    for routed in routed_layers if not ws else ():
        why = _ep_refusal(routed)
        if why is not None:
            reasons[why] = reasons.get(why, 0) + 1
    if reasons:
        # One layout for every layer (and rank): refuse rather than mix.
        raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: EP experts cannot be stacked: {reasons}")
    from vllm_torchtpu.layers.adapter import moe_tp_dense

    ka_layers = [m for m in routed_layers if moe_tp_dense.active(m)]
    for m in ka_layers:
        if moe_tp_dense.operands(m)[1].dtype != torch.float32:
            raise RuntimeError("TPU_MINIMAX_M3_MK_BACKBONE: TP-dense scales are not f32")
    # TPU_MOE_TP_DENSE_STACK_NATIVE: the ka_tw / ka_ts stacks already exist (built row by row at load, adopted: no
    # restack_ka). MODE=ws without dual: the all-KA program reads no EP stack (mkb_ws.arm_ws checks the KA segment
    # covers every program layer), so the EP experts stay per layer too (no restack_ep: prefill and the non-WS steps
    # read them like RESTACK=0)
    ka_native = is_native(KA_GROUPS[0])
    if ka_native and (bad := ka_native_refusals(ka_layers)):
        raise RuntimeError("TPU_MOE_TP_DENSE_STACK_NATIVE: " + "; ".join(bad))
    ep_restack = not ws and not (ka_native and ws_mode)
    if ep_restack:
        restack_ep(routed_layers)
    if ka_layers and not ws and not ka_native:
        restack_ka(ka_layers)
    if ka_native and ep_restack:
        for m in ka_layers:  # the stacked ops take one row for both groups (restack_ka's check)
            if ka_row(m) != ep_row(m):
                raise RuntimeError(f"mkb_layout: {getattr(m, 'layer_name', m)} native TP-dense row {ka_row(m)} != EP "
                                   f"row {ep_row(m)} (TP-dense layers must be the first MoE layers)")
    # ws + dual with TP-dense (Kernel A) layers (moe_tp_dense builds both copies: a MODE=full extra plan,
    # TPU_MINIMAX_M3_MK_BACKBONE_PLANS): the EP experts stay per layer, so the Kernel A copies do too (no ka_* stacks;
    # Kernel A and the full plan read each layer's own _tpd_w / _tpd_s, the RESTACK=0 form)
    tp_layers = [m for m in routed_layers if hasattr(m, TP_ATTRS[0])]
    if tp_layers:
        from vllm_torchtpu.layers.adapter import moe_tp_only

        if not moe_tp_only.DUAL or len(tp_layers) != len(routed_layers):
            raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE: TP copies on {len(tp_layers)} of {len(routed_layers)} "
                               f"MoE layers under TPU_MOE_EXPERT_LAYOUT={moe_tp_only.LAYOUT} (stacks need dual, "
                               "every layer)")
        restack_tp(routed_layers, check_ep=not ws)
    # MODE=ws: the program reads the router / bias copies of every MoE layer at its MoE row (offset 0), whether or not
    # a layer also has the TP-dense copy (Kernel A of a MODE=full extra plan); otherwise the EP layers after the
    # Kernel A ones
    ep_layers = list(moe_layers) if ws_mode else [ly for ly, m in zip(moe_layers, routed_layers)
                                                  if not moe_tp_dense.active(m)]
    if ep_layers:
        copy_ep(ep_layers, moe_offset=len(routed_layers) - len(ep_layers))
    xla = [n.strip() for n in envs.TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS.replace("+", ",").split(",") if n.strip()]  # "+" too (comma-separated recipe env lists)
    if xla:
        groups = _xla_linear_groups(_decoder_layers(model), xla)
        for g in ("sh_gu", "sh_dn"):
            # Kernel A reads the stacked scales in place: an astype would copy the stack.
            if not ws_mode and g in groups and any(m.weight_scale.dtype != torch.float32 for m in groups[g]):
                # (MODE=ws copies: the program casts the small scale rows itself)
                raise RuntimeError(f"TPU_MINIMAX_M3_MK_BACKBONE_XLA_STACKS=shared: {g} scales are not f32")
        for g, mods in groups.items():
            restack_linears(g, mods, copy=ws_mode)
        if "sh_gu" in groups and not ws_mode:
            for ly, routed in zip(moe_layers, routed_layers):
                sh = ly.block_sparse_moe.shared_experts
                rows = {row(sh.gate_up_proj, "sh_gu_w"), row(sh.down_proj, "sh_dn_w")}
                want = tp_row(routed) if ws else ep_row(routed)
                if rows != {want}:
                    raise RuntimeError(f"mkb_layout: shared rows {rows} != MoE row {want} "
                                       "(Kernel A reads both at one layer row)")
    if not ws:
        _prebuild_ep_ops(routed_layers)  # (EP per layer + native TP-dense: the "ka" op keys)
    moved = sum(g["bytes"] for g in _STATS["groups"].values() if not g["copy"])
    copied = sum(g["bytes"] for g in _STATS["groups"].values() if g["copy"])
    logger.warning("[mkb-layout] TPU_MINIMAX_M3_MK_BACKBONE=1: groups %s; restacked %.3f GiB, MKB-only copies "
                   "%.3f GiB (added HBM), %.1f s, ep_moe_offset %s",
                   {g: v["shape"] for g, v in _STATS["groups"].items()}, moved / 2**30, copied / 2**30,
                   _STATS["seconds"], _STATS.get("ep_moe_offset"))
