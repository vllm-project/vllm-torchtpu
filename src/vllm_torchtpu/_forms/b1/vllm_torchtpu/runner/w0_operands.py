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
- ``static``: the static tables, packed into int32 operands (one in
  Compare's serve build), uploaded once at bind;
- ``scratch``: rows the kernel writes before it reads, allocated once;
- ``pool``: the engine's unified pool, plain: every pool operand (the GDN
  served pool, the QSA paired KV pool, the packed key pool) is declared
  f8e4m3fn [pool_pages, 512, 1, 4, 256] and binds that one tensor, the
  kernel making any word view inside (GDN pages at m 1 and the QSA rows are
  tables into it: the program reads and writes them in place);
- ``streams``, ``table``: per step (runner/w0_step.py, runner/w0_tables.py).

The outputs are bound by role too (``check_outputs``): the streams, the mixed
rows and the sink are the call's returned values at the shapes the tail and
the engine's sink take.

The op limits of design 4.4 are checked at arm: at most 64 arguments of the
torch op (the operand list counts once), entries plus outputs plus 1 under
1,024, and at most 4 operands whose history holds a host-to-device copy
(each static operand, and what the weight packer uploads; a packed operand
computed on the device is not).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import torch

from vllm_torchtpu.runner.w0_interface import OUTPUT_ROLES, ROLES, ROW_OUTPUT_ROLES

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
    # Every pool operand's name, each bound to the engine's one pool tensor.
    pools: dict[str, torch.Tensor]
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


def bind_pools(slots, pool: torch.Tensor) -> dict[str, torch.Tensor]:
    """The engine's pool bound to every pool operand: each declared at the
    pool's own shape and dtype (Compare's ``pool_pages`` at the engine's
    pages), so the call takes the one tensor whole, never a view or copy."""
    if not slots:
        raise W0BindError("W0 program declares no pool operand")
    bad = [
        f"{o.name} {tuple(o.shape)} {o.dtype}"
        for o in slots
        if tuple(o.shape) != tuple(pool.shape) or o.dtype != pool.dtype
    ]
    if bad:
        raise W0BindError(
            f"W0 pool operands {bad} are not the engine's pool "
            f"{tuple(pool.shape)} {pool.dtype} (build the program at the "
            "engine's pool_pages)"
        )
    return {o.name: pool for o in slots}


def check_outputs(spec: Any, sink: torch.Tensor) -> dict[str, str]:
    """The call's outputs by role: one each of the streams, the mixed rows
    and the sink, at the shapes the tail reads and the engine's sink takes
    (the program's sink rows past ``rows`` are never written and not
    copied); returns {role: output name}."""
    b = spec.binding
    unknown = sorted({o.role for o in spec.outputs} - set(OUTPUT_ROLES))
    if unknown:
        raise W0BindError(f"W0 output roles {unknown} have no binding")
    want = {
        "out_streams": ((b.rows, b.hc * b.hidden), torch.bfloat16),
        "out_mixed": ((b.rows, b.hidden), torch.bfloat16),
    }
    names = {}
    for role in ROW_OUTPUT_ROLES:
        slots = [o for o in spec.outputs if o.role == role]
        if len(slots) != 1:
            raise W0BindError(
                f"W0 needs one {role} output, the program declares {len(slots)}"
            )
        (o,) = slots
        if role == "sink":
            ok = (
                o.dtype == sink.dtype
                and tuple(o.shape[1:]) == tuple(sink.shape[1:])
                and b.rows <= o.shape[0]
                and b.rows <= sink.shape[0]
            )
            what = f"the engine's sink {tuple(sink.shape)} {sink.dtype}"
        else:
            ok = (tuple(o.shape), o.dtype) == want[role]
            what = f"{want[role][0]} {want[role][1]}"
        if not ok:
            raise W0BindError(f"W0 output {o.name} {o.shape} {o.dtype} against {what}")
        names[role] = o.name
    return names


def bind(
    program: Any, model: Any, device: Any, pool: torch.Tensor, sink: torch.Tensor
) -> Operands:
    """Binds the engine's pool to every pool operand and the outputs by role,
    packs the non-expert weights, collects the experts in place, makes the
    static tables and allocates the scratch."""
    spec = program.spec
    unknown = sorted({o.role for o in spec.operands} - set(ROLES))
    if unknown:
        raise W0BindError(f"W0 operand roles {unknown} have no binding")
    by_role = {r: [o for o in spec.operands if o.role == r] for r in ROLES}
    if len(by_role["streams"]) != 1:
        raise W0BindError(
            "W0 needs one streams operand, the program declares "
            f"{len(by_role['streams'])}"
        )
    pools = bind_pools(by_role["pool"], pool)
    check_outputs(spec, sink)
    weights = dict(program.pack_weights(model))
    experts = dict(program.expert_tensors(model))
    static = dict(program.static_tables(device))
    _check_declared("weights", weights, by_role["weight"])
    _check_declared("experts", experts, by_role["expert"])
    _check_declared("static tables", static, by_role["static"])
    unpacked = [n for n, t in static.items() if t.dtype != torch.int32 or t.ndim != 1]
    if unpacked:
        raise W0BindError(
            f"W0 static operands {unpacked} are not packed int32 words "
            "(the program unpacks its static tables inside its entry)"
        )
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
        pools=pools,
        n_operands=len(spec.operands),
        uploaded=len(static) + int(program.packer_uploads),
        n_outputs=len(spec.outputs),
    )
    check_limits(ops)
    return ops
