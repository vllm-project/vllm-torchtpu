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
"""q38 W0: operand binding of the non-QSA items (design 4.4).

Every operand of the program (runner/w0_interface.py ``spec.operands``) is
bound by its role:

- ``expert``: served's stored routed-expert tensors, read in place: each is
  the parameter itself, a base tensor over its whole storage, so neither a
  copy nor a per-call ``execute_as_strided`` program is made for it;
- ``weight``: the program's packed copies of the other weights of layers
  1-47, built once at load by the program's packer; each a fresh device
  tensor of the declared shape and dtype;
- ``static``: the rank's static tables, packed into int32 operands (one in
  Compare's serve build, ``serve:static``), uploaded once at bind;
- ``scratch``: buffers the kernel writes before it reads, allocated once and
  zeroed (Compare's SparseCore lane flags start at zero);
- ``plant``: the router's plant, which live routing never reads: allocated
  once, zeros;
- ``zero``: the run-time zero a SparseCore lane step's calls take;
- ``pool``: the engine's unified pool, plain: every pool operand (the GDN
  served pool, the QSA paired KV pool, the packed key pool) is declared
  f8e4m3fn [pool_pages, 512, 1, 4, 256] and binds that one tensor, the
  kernel making any word view inside (GDN pages at m 1 and the QSA rows are
  tables into it: the program reads and writes them in place);
- ``embed``, ``ple_table``: engine tensors read in place, by the name the
  operand's ``what`` gives (the embedding share, layer 1's PLE storage
  table): each the engine's tensor itself, a whole base tensor of the
  declared shape and dtype, never copied; a ``bind`` operand of
  ``ENGINE_BIND`` (the PLE table's scale) likewise;
- ``streams``, ``tokens``, ``ple_ids``, ``table``, ``step``: per step
  (runner/w0_step.py,
  runner/w0_tables.py): a table the engine's device fill makes
  (``FILL_DEVICE``, one of ``FILLED_TABLES``), an operand the program's
  host builder fills (``FILL_HOST``), every host operand of a step packed
  into one upload, or an input of the program's own device fill the step
  model lays from the forward context (``FILL_FORWARD``, by its ``what``);
- ``bind``: an input of the program's device fill made once at bind from
  the engine's QSA constants (``Program.bind_arrays``: the rotary rows, the
  KV scales), uploaded once, each at its declared shape and dtype.

The outputs are bound by role too (``check_outputs``): the streams, the mixed
rows and the sink are the call's returned values at the shapes the tail and
the engine's sink take.

The op limits of design 4.4 are checked at arm: at most 64 arguments of the
torch op (the operand list counts once), entries plus outputs plus 1 under
1,024, and at most 4 operands whose history holds a host-to-device copy
(each static operand, the step's host pack, each bind operand, and what the
weight packer uploads; a packed operand computed on the device is not).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.runner.w0_interface import (
    ENGINE_BIND,
    FILL_DEVICE,
    FILL_FORWARD,
    FILL_HOST,
    FILLED_TABLES,
    FORWARD_INPUTS,
    IN_PLACE_ROLES,
    OUTPUT_ROLES,
    ROLES,
    ROW_OUTPUT_ROLES,
)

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
    # Plants and the zero: allocated once, never read for a value.
    fixed: dict[str, torch.Tensor]
    n_operands: int
    uploaded: int
    n_outputs: int
    # The device fill's bind operands, uploaded once at bind, and the bind
    # operands that are engine tensors read in place.
    bound: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    # Each packed weight's and bind operand's digest (``array_digest`` of the
    # host array it was made from), where the program states it.
    digests: dict[str, str] = dataclasses.field(default_factory=dict)
    # The weights and bind operands that are another program's tensors
    # (``bind(share=...)``), by name.
    shared: tuple[str, ...] = ()
    # Engine tensors read in place by role (``IN_PLACE_ROLES``), by operand.
    inplace: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)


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
    from vllm_torchtpu.models.qwen4_exp.experimental.megakernel.runtime.operand_hold import (  # noqa: E501
        hbm_summary,
    )

    shared = set(ops.shared)
    held = {**ops.weights, **ops.bound}
    own = [
        *(t for n, t in held.items() if n not in shared),
        *ops.static.values(),
        *ops.scratch.values(),
        *ops.fixed.values(),
    ]
    line = (
        f"packed + static + scratch + plants + bind {hbm_summary(own, model)}; "
        f"experts {hbm_summary(list(ops.experts.values()), model)}"
    )
    if shared:
        nbytes = sum(
            t.numel() * t.element_size() for n, t in held.items() if n in shared
        )
        line += (
            f"; {len(shared)} weights and bind operands ({nbytes / 2**30:.2f} GiB) "
            "are the first program's tensors, not counted above"
        )
    return line


def _whole_storage(t: torch.Tensor) -> bool:
    """A contiguous tensor at offset 0 whose storage holds exactly its bytes
    (a base tensor, or a view of one over all of it: the resident PLE table
    is its loaded weight's storage reshaped, which stock's lookup takes every
    step the same way)."""
    if t.storage_offset() != 0 or not t.is_contiguous():
        return False
    return t.untyped_storage().nbytes() == t.numel() * t.element_size()


def bind_in_place(slots, engine_tensor) -> dict[str, torch.Tensor]:
    """Each slot's engine tensor (``engine_tensor(what)``), checked to be of
    the slot's shape and dtype over its whole storage (``_whole_storage``):
    read in place, never a copy or a partial view."""
    out, bad = {}, []
    for o in slots:
        if engine_tensor is None:
            bad.append(f"{o.name} ({o.role} {o.what!r}): no engine tensors to bind")
            continue
        t = engine_tensor(o.what)
        if t is None:
            bad.append(f"{o.name} ({o.role}): the engine holds no {o.what!r}")
        elif tuple(t.shape) != tuple(o.shape) or t.dtype != o.dtype:
            bad.append(
                f"{o.name} ({o.role} {o.what!r}): engine {tuple(t.shape)} {t.dtype}, "
                f"the program {tuple(o.shape)} {o.dtype}"
            )
        elif not _whole_storage(t):
            bad.append(
                f"{o.name} ({o.role} {o.what!r}): partial storage "
                f"(offset {t.storage_offset()}, contiguous {t.is_contiguous()})"
            )
        else:
            out[o.name] = t
    if bad:
        raise W0BindError("W0 engine tensors not readable in place: " + "; ".join(bad))
    return out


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


def check_outputs(
    spec: Any, sink: torch.Tensor, unattached_sink: bool = False
) -> dict[str, str]:
    """The call's outputs by role: one each of the streams, the mixed rows
    and the sink, at the shapes the tail reads and the engine's sink takes
    (the program's sink rows past ``rows`` are never written and not
    copied); returns {role: output name}. ``unattached_sink`` (no MTP draft
    reads the engine's sink): a program may return no sink."""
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
        if role == "sink" and not slots and unattached_sink:
            continue
        if len(slots) != 1:
            raise W0BindError(
                f"W0 needs one {role} output, the program declares {len(slots)}"
                + (
                    " (the MTP draft reads it under "
                    "VLLM_TPU_QSA_DRAFT_SHARED_SELECTION)"
                    if role == "sink"
                    else ""
                )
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


def check_fills(program: Any) -> None:
    """Every per-step operand has a filler: a device-filled table is one the
    engine's fill makes, a device-filled step operand has no engine rule, a
    step operand laid from the forward context is an input the engine knows
    (``FORWARD_INPUTS``), and host-filled operands need the program's host
    builder."""
    spec = program.spec
    bad = []
    for o in spec.operands:
        if o.role not in ("table", "step"):
            continue
        if o.fill == FILL_DEVICE and (
            o.role == "step" or (o.what or o.name) not in FILLED_TABLES
        ):
            bad.append(f"{o.name}: no device fill in the engine")
        elif o.fill == FILL_FORWARD and (
            o.role != "step" or o.what not in FORWARD_INPUTS
        ):
            bad.append(f"{o.name}: no forward-context input {o.what!r} of the engine")
        elif o.fill not in (FILL_DEVICE, FILL_HOST, FILL_FORWARD):
            bad.append(f"{o.name}: fill {o.fill!r}")
    if bad:
        raise W0BindError("W0 per-step operands without a filler: " + "; ".join(bad))
    host = spec.filled(FILL_HOST)
    if host and not program.host_ready:
        raise W0BindError(
            f"W0 program has {len(host)} host-filled operands "
            f"({', '.join(o.name for o in host)}) and no host builder the engine "
            "can call"
        )


def bind(
    program: Any,
    model: Any,
    device: Any,
    pool: torch.Tensor,
    sink: torch.Tensor,
    *,
    rank: int = 0,
    tensors: Any = None,
    constants: tuple | None = None,
    unattached_sink: bool = False,
    share: Operands | None = None,
    engine_tensor: Any = None,
) -> Operands:
    """Binds the engine's pool to every pool operand and the outputs by role,
    checks every per-step operand's filler, packs the non-expert weights
    (``tensors``: the engine's tensors by checkpoint name, runner/
    w0_weights.py), collects the experts in place, makes the rank's static
    tables, uploads the bind operands made from ``constants`` (the QSA layers'
    KV scale pair and rotary rows, runner/w0_tables.py ``qsa_constants``) and
    allocates the scratch, the plants and the zero. With ``share`` (another
    program's operands in the same process), a packed weight or bind operand
    whose name and digest equal one of ``share``'s is that tensor, not a
    second copy. ``engine_tensor(what)`` gives the engine tensors read in
    place (``IN_PLACE_ROLES`` and ``ENGINE_BIND``) by name.
    ``unattached_sink``: see ``check_outputs``."""
    spec = program.spec
    unknown = sorted({o.role for o in spec.operands} - set(ROLES))
    if unknown:
        raise W0BindError(f"W0 operand roles {unknown} have no binding")
    by_role = {r: [o for o in spec.operands if o.role == r] for r in ROLES}
    rows = {r: len(by_role[r]) for r in ("streams", "tokens", "ple_ids")}
    if rows not in (
        {"streams": 1, "tokens": 0, "ple_ids": 0},
        {"streams": 0, "tokens": 1, "ple_ids": 1},
    ):
        raise W0BindError(
            "W0 needs one streams operand, or one tokens and one ple_ids "
            f"operand; the program declares {rows}"
        )
    pools = bind_pools(by_role["pool"], pool)
    check_outputs(spec, sink, unattached_sink)
    check_fills(program)
    if share is None:
        weights = dict(program.pack_weights(model, tensors))
    else:
        reuse = {
            n: (share.digests[n], t)
            for n, t in share.weights.items()
            if n in share.digests
        }
        weights = dict(program.pack_weights(model, tensors, reuse=reuse))
    # Duck-typed: the test double states no digests.
    digests = dict(getattr(program, "weight_digests", {}))
    experts = dict(program.expert_tensors(model))
    static = dict(program.static_tables(device, rank))
    _check_declared("weights", weights, by_role["weight"])
    # In the program's call order on every rank: the packer's order varies by
    # rank, and the step model takes the weights as parameters in this order,
    # so another order is another graph on that rank (resource gate B
    # a TPU run: two weights swapped between ranks 0 and 1).
    weights = {o.name: weights[o.name] for o in by_role["weight"]}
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
    engine_bind = [o for o in by_role["bind"] if o.what in ENGINE_BIND]
    inplace = bind_in_place(
        [o for r in IN_PLACE_ROLES for o in by_role[r]], engine_tensor
    )
    bound = {}
    made = [o for o in by_role["bind"] if o.what not in ENGINE_BIND]
    if made:
        if constants is None:
            raise W0BindError(
                f"W0 bind operands {[o.name for o in made]} and no QSA "
                "constants to make them from"
            )
        scales, rope = constants
        arrays = program.bind_arrays(rope, scales)
        bound = {
            n: torch.from_numpy(np.ascontiguousarray(a)) for n, a in arrays.items()
        }
        _check_declared("bind operands", bound, made)
        from vllm_torchtpu.runner.w0_program import array_digest

        digests.update((n, array_digest(a)) for n, a in arrays.items())
        theirs = {} if share is None else share.bound
        bound = {
            o.name: theirs[o.name]
            if o.name in theirs
            and share is not None
            and share.digests.get(o.name) == digests[o.name]
            else bound[o.name].to(device)
            for o in made
        }
    uploaded_bind = sum(
        1 for n, t in bound.items() if share is None or t is not share.bound.get(n)
    )
    bound.update(bind_in_place(engine_bind, engine_tensor))
    scratch = {
        o.name: torch.zeros(o.shape, dtype=o.dtype, device=device)
        for o in by_role["scratch"]
    }
    fixed = {
        o.name: torch.zeros(o.shape, dtype=o.dtype, device=device)
        for o in by_role["plant"] + by_role["zero"]
    }
    host_pack = 1 if spec.filled(FILL_HOST) else 0
    ops = Operands(
        weights=weights,
        experts=experts,
        static=static,
        scratch=scratch,
        pools=pools,
        fixed=fixed,
        n_operands=len(spec.operands),
        uploaded=len(static) + host_pack + uploaded_bind + int(program.packer_uploads),
        n_outputs=len(spec.outputs),
        bound=bound,
        digests=digests,
        shared=()
        if share is None
        else tuple(
            n
            for n, t in {**weights, **bound}.items()
            if t is share.weights.get(n) or t is share.bound.get(n)
        ),
        inplace=inplace,
    )
    check_limits(ops)
    return ops
