# SPDX-License-Identifier: Apache-2.0
"""q38 W0: operand binding of the non-QSA items (design 4.4).

Every operand of the program (runner/w0_interface.py ``spec.operands``) is
bound by its role:

- ``expert``: served's stored routed-expert tensors, read in place: each is
  the parameter itself, a base tensor over its whole storage, so neither a
  copy nor a per-call ``execute_as_strided`` program is made for it;
- ``weight``: the program's packed copies of the other weights of layers
  1-47, built once at load by the program's packer; each a fresh device
  tensor of the declared shape and dtype;
- ``static``: static tables made once at bind;
- ``scratch``: rows the kernel writes before it reads, allocated once;
- ``pool``: the engine's unified pool, plain (GDN pages at m 1 are tables
  into it: the program reads and writes each (layer, request) page in place);
- ``streams``, ``out_mixed``, ``out_streams``, ``sink``, ``table``: per step
  (runner/w0_step.py, runner/w0_tables.py).

The op limits of design 4.4 are checked at arm: at most 64 arguments of the
torch op (the operand list counts once), entries plus outputs plus 1 under
1,024, and at most 4 operands whose history holds a host-to-device copy
(operands made by upload; a packed operand computed on the device is not).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import torch

from vllm_torchtpu.runner.w0_interface import ROLES as _ROLES

MAX_OP_ARGS = 64
MAX_ENTRIES = 1024
MAX_UPLOADED = 4
# Arguments of the program's torch op: the operand list.
OP_ARGS = 1


class W0BindError(RuntimeError):
    pass


@dataclasses.dataclass
class Operands:
    weights: dict[str, torch.Tensor]
    experts: dict[str, torch.Tensor]
    static: dict[str, torch.Tensor]
    scratch: dict[str, torch.Tensor]
    n_operands: int
    uploaded: int
    n_outputs: int


def _is_whole_base(t: torch.Tensor) -> bool:
    """A tensor that is its storage: no view, offset 0, contiguous, and the
    storage holds exactly its bytes."""
    if t._base is not None or t.storage_offset() != 0 or not t.is_contiguous():
        return False
    return t.untyped_storage().nbytes() == t.numel() * t.element_size()


def check_in_place(
    experts: dict[str, torch.Tensor], params: Sequence[torch.Tensor]
) -> None:
    """Every expert operand is one of the model's parameters (the same
    storage) and a whole base tensor."""
    ptrs = {int(p.untyped_storage().data_ptr()) for p in params}
    bad = []
    for name, t in experts.items():
        if int(t.untyped_storage().data_ptr()) not in ptrs:
            bad.append(f"{name}: not a parameter's storage")
        elif not _is_whole_base(t):
            bad.append(
                f"{name}: a view or partial storage (offset {t.storage_offset()}, "
                f"contiguous {t.is_contiguous()}, base {t._base is not None})"
            )
    if bad:
        raise W0BindError(
            f"W0 experts are not read in place ({len(bad)} of {len(experts)}): "
            + "; ".join(bad[:8])
        )


def check_limits(ops: Operands) -> dict[str, int]:
    """Design 4.4's op limits; raises W0BindError with every breach."""
    counts = {
        "op_args": OP_ARGS,
        "entries_plus_outputs_plus_1": ops.n_operands + ops.n_outputs + 1,
        "uploaded": ops.uploaded,
    }
    why = []
    if counts["op_args"] > MAX_OP_ARGS:
        why.append(f"{counts['op_args']} op arguments > {MAX_OP_ARGS}")
    if counts["entries_plus_outputs_plus_1"] >= MAX_ENTRIES:
        why.append(
            "entries + outputs + 1 = "
            f"{counts['entries_plus_outputs_plus_1']} >= {MAX_ENTRIES}"
        )
    if counts["uploaded"] > MAX_UPLOADED:
        why.append(f"{counts['uploaded']} uploaded operands > {MAX_UPLOADED}")
    if why:
        raise W0BindError("W0 operand limits: " + "; ".join(why))
    return counts


def _check_declared(kind: str, got: dict[str, torch.Tensor], slots) -> None:
    want = {o.name: o for o in slots}
    missing = sorted(set(want) - set(got))
    extra = sorted(set(got) - set(want))
    if missing or extra:
        raise W0BindError(f"W0 {kind}: missing {missing[:8]}, not declared {extra[:8]}")
    for name, t in got.items():
        o = want[name]
        if o.shape and tuple(t.shape) != tuple(o.shape):
            raise W0BindError(f"W0 {kind} {name}: shape {tuple(t.shape)} != {o.shape}")
        if o.dtype is not None and t.dtype != o.dtype:
            raise W0BindError(f"W0 {kind} {name}: dtype {t.dtype} != {o.dtype}")


def hbm_line(ops: Operands, model: Any) -> str:
    """What the operands add to HBM: packed copies, static tables and scratch
    count; the experts (parameters) do not."""
    from vllm_torchtpu.megakernel_runtime.operand_hold import hbm_summary

    own = [*ops.weights.values(), *ops.static.values(), *ops.scratch.values()]
    return (
        f"packed + static + scratch {hbm_summary(own, model)}; "
        f"experts {hbm_summary(list(ops.experts.values()), model)}"
    )


def bind(program: Any, model: Any, device: Any) -> Operands:
    """Packs the non-expert weights, collects the experts in place, makes the
    static tables and allocates the scratch."""
    spec = program.spec
    unknown = sorted({o.role for o in spec.operands} - set(_ROLES))
    if unknown:
        raise W0BindError(f"W0 operand roles {unknown} have no binding")
    by_role = {r: [o for o in spec.operands if o.role == r] for r in _ROLES}
    for role in ("streams", "out_mixed", "out_streams", "sink"):
        if len(by_role[role]) != 1:
            raise W0BindError(
                f"W0 needs one {role} operand, the program declares "
                f"{len(by_role[role])}"
            )
    if not by_role["pool"]:
        raise W0BindError("W0 program declares no pool operand")
    weights = dict(program.pack_weights(model))
    experts = dict(program.expert_tensors(model))
    static = dict(program.static_tables(device))
    _check_declared("weights", weights, by_role["weight"])
    _check_declared("experts", experts, by_role["expert"])
    _check_declared("static tables", static, by_role["static"])
    check_in_place(experts, list(model.parameters()))
    for name, w in weights.items():
        if not _is_whole_base(w):
            raise W0BindError(
                f"W0 packed weight {name} is a view; pack it as a fresh tensor"
            )
    scratch = {
        o.name: torch.empty(o.shape, dtype=o.dtype, device=device)
        for o in by_role["scratch"]
    }
    ops = Operands(
        weights=weights,
        experts=experts,
        static=static,
        scratch=scratch,
        n_operands=len(spec.operands),
        uploaded=int(program.uploaded_operands),
        n_outputs=len(spec.outputs),
    )
    check_limits(ops)
    return ops
