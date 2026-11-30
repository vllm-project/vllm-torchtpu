# SPDX-License-Identifier: Apache-2.0
"""VLLM_TPU_MK_WHOLE_DIRECT_EXEC: call a compiled program's executable directly.

A ``support_torch_compile`` call walks a chain of Python layers before the
executable runs: the decorator, ``AOTCompiledFunction.__call__``, the Dynamo
bytecode that gathers the graph operands, ``VllmSerializableFunction``, the
FX ``split_gm``, ``PiecewiseBackend``, the 1-tuple unwrap, the AOTAutograd
runtime wrapper (with its input-mutation epilogue) and
``TorchTpuCompiledExecutable.__call__``. At a few hundred operands the layers
after the bytecode cost tens of microseconds per call and do the same thing on
every call of one bucket.

``DirectExec`` keeps the bytecode, which re-reads every operand on every call,
and replaces the backend function the bytecode calls with an ``_Interceptor``.
The first call of each bucket goes down the normal chain while the interceptor
records what the chain resolves to: the one executable that ran and the
operands it was given, the ``copy_`` calls of the mutation epilogue, and where
each returned value came from, all matched by object identity. Later calls of
that bucket pick the operands out of the bytecode's argument list in the
recorded order, call the executable's runner, replay the epilogue copies and
rebuild the outputs. A call whose bucket was never recorded, or whose record is
not a plain "operands in, outputs out, copies back" shape, takes the normal
chain. With the flag off nothing here is constructed.
"""

from __future__ import annotations

import operator
import types
from typing import Any

import torch

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_MARK_ATTR = "_dynamo_propagated_dynamic_indices"
# Tensor methods that change a tensor in place in a way the record cannot
# replay; seen during a recording, they make the bucket unsupported.
_UNREPLAYABLE_METHODS = ("set_", "as_strided_", "resize_", "detach_")
_CONSTANT_TYPES = (type(None), bool, int, float)

# Executable classes whose `__call__` is the end of the chain. Tests add a
# stand-in class; on TPU it is torch_tpu's TorchTpuCompiledExecutable.
LEAF_TYPES: list[type] = []


def _leaf_types() -> list[type]:
    if not LEAF_TYPES:
        try:
            from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
                TorchTpuCompiledExecutable,
            )
        except ImportError:
            return []
        LEAF_TYPES.append(TorchTpuCompiledExecutable)
    return LEAF_TYPES


class _Unsupported:
    __slots__ = ("reason",)

    def __init__(self, reason: str) -> None:
        self.reason = reason


def _rebuild(spec: tuple, outs: Any, args: Any) -> Any:
    """A nested output (kind 3 item) from the runner outputs and arguments."""
    typ, sub = spec
    items = []
    for kind, idx in sub:
        if kind == 0:
            items.append(outs[idx])
        elif kind == 1:
            items.append(args[idx])
        elif kind == 2:
            items.append(idx)
        else:
            items.append(_rebuild(idx, outs, args))
    return typ(items)


class _Entry:
    """One bucket's record: operand order, runner, epilogue copies, outputs."""

    __slots__ = (
        "runner",
        "boxed",
        "take",
        "n_in",
        "consts",
        "ints",
        "dups",
        "copies",
        "out_kind",
        "out_items",
        "marks",
        "flat",
        "take_idx",
        "held_versions",
    )

    def call(self, args: tuple) -> Any:
        for x, hv in self.held_versions:
            if getattr(x, "_version", 0) != hv:
                return None
        for i, v in self.ints:
            if args[i] != v:
                return None
        for i, j in self.dups:
            if args[i] is not args[j]:
                return None
        if self.flat:
            # Unboxed, all tensors: itemgetter's tuple is the runner's argument.
            outs = self.runner(self.take(args))
        else:
            if self.n_in == 1:
                ops = [self.take(args)]
            elif self.n_in:
                ops = list(self.take(args))
            else:
                ops = []
            for pos, value in self.consts:
                ops.insert(pos, value)
            outs = self.runner((ops,)) if self.boxed else self.runner(tuple(ops))
        for ai, oi in self.copies:
            args[ai].copy_(outs[oi])
        items = []
        for kind, idx in self.out_items:
            if kind == 0:
                items.append(outs[idx])
            elif kind == 1:
                items.append(args[idx])
            elif kind == 2:
                items.append(idx)
            else:
                items.append(_rebuild(idx, outs, args))
        for pos, dims in self.marks:
            t = items[pos]
            if hasattr(t, _MARK_ATTR):
                getattr(t, _MARK_ATTR).update(dims)
            else:
                setattr(t, _MARK_ATTR, set(dims))
        if self.out_kind is tuple:
            return tuple(items)
        if self.out_kind is list:
            return items
        return items[0]


def _traced_call(fn: Any, args: Any, kwargs: Any = None, tensors: Any = None):
    """Run ``fn(*args, **kwargs)`` once, watching the executable calls, the
    ``Tensor.copy_`` calls and any in-place change no record can replay.
    ``tensors`` (default: the tensors of ``args``) are the ones whose version
    counters are compared. Returns (result, executable calls, copies, versions
    before, unreplayable)."""
    leaf_calls: list = []
    copies: list = []
    bad: list[str] = []
    if tensors is None:
        tensors = args
    versions = {}
    for i, a in enumerate(tensors):
        if isinstance(a, torch.Tensor) and not a.is_inference():
            versions[i] = a._version
    grad_before = torch.is_grad_enabled()
    saved: list = []

    def leaf_call(orig_call):
        def call(exe, *a, **k):
            out = orig_call(exe, *a, **k)
            leaf_calls.append((exe, a, k, out))
            return out

        return call

    for cls in _leaf_types():
        saved.append((cls, "__call__", cls.__dict__.get("__call__")))
        cls.__call__ = leaf_call(cls.__call__)
    orig_copy = torch.Tensor.copy_

    def copy_(dst, src, *a, **k):
        copies.append((dst, src, bool(a or k), len(leaf_calls)))
        return orig_copy(dst, src, *a, **k)

    saved.append((torch.Tensor, "copy_", torch.Tensor.__dict__.get("copy_")))
    torch.Tensor.copy_ = copy_
    for name in _UNREPLAYABLE_METHODS:
        orig_m = getattr(torch.Tensor, name)

        def unreplayable(t, *a, _n=name, _o=orig_m, **k):
            bad.append(f"Tensor.{_n}")
            return _o(t, *a, **k)

        saved.append((torch.Tensor, name, torch.Tensor.__dict__.get(name)))
        setattr(torch.Tensor, name, unreplayable)
    try:
        result = fn(*args, **(kwargs or {}))
    finally:
        for cls, name, orig in reversed(saved):
            if orig is None:
                delattr(cls, name)
            else:
                setattr(cls, name, orig)
    if torch.is_grad_enabled() != grad_before:
        bad.append("grad mode changed")
    return result, leaf_calls, copies, versions, bad


class _Interceptor:
    """Stands in for the backend function the Dynamo bytecode calls."""

    def __init__(self, orig: Any, owner: DirectExec) -> None:
        self.orig = orig
        self.owner = owner
        self.entries: dict[tuple, Any] = {}
        self.k0: int | None = None
        self.int_idx: tuple[int, ...] = ()
        # DirectExec snapshot building: (key, args) of the calls seen while set.
        self.capture: list | None = None
        self.last_result: Any = None
        self._bid_name: str = "" 

    def __getattr__(self, name: str) -> Any:
        return getattr(self.orig, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs or not args:
            return self.orig(*args, **kwargs)
        if self.k0 is None:
            self._layout(args)
        try:
            # What PiecewiseBackend picks the compiled bucket by: the SymInt
            # arguments, else the leading dimension of the first tensor.
            key = (len(args), args[self.k0].shape[0], *[args[i] for i in self.int_idx])
        except (AttributeError, IndexError):
            key = None
        if key is None or not all(type(args[i]) is int for i in self.int_idx):
            self.owner.stats["fallback"] += 1
            return self.orig(*args)
        owner_cap = self.owner._active_capture
        cap_idx = None
        if self.capture is not None:
            self.capture.append((key, args))
        if owner_cap is not None:
            cap_idx = len(owner_cap)
            owner_cap.append([self, key, args, None])
        entry = self.entries.get(key)
        if entry is None:
            out = self._record(key, args)
            if self.capture is not None:
                self.last_result = out
            if cap_idx is not None:
                owner_cap[cap_idx][3] = out
            return out
        if type(entry) in (_Entry, _MultiEntry):
            out = entry.call(args)
            if out is not None:
                self.owner.stats["direct"] += 1
                if self.capture is not None:
                    self.last_result = out
                if cap_idx is not None:
                    owner_cap[cap_idx][3] = out
                return out
        self.owner.stats["fallback"] += 1
        out = self.orig(*args)
        if self.capture is not None:
            self.last_result = out
        if cap_idx is not None:
            owner_cap[cap_idx][3] = out
        return out

    def _layout(self, args: tuple) -> None:
        self.k0 = next(
            (i for i, a in enumerate(args) if isinstance(a, torch.Tensor)), len(args)
        )
        self.int_idx = tuple(i for i, a in enumerate(args) if type(a) is int)

    def _record(self, key: tuple, args: tuple) -> Any:
        stats = self.owner.stats
        stats["record"] += 1
        result, leaf_calls, copies, versions, bad = _traced_call(self.orig, args)
        entry = self._build(args, leaf_calls, copies, versions, result, bad)
        self.entries[key] = entry
        if type(entry) is _Entry:
            logger.info(
                "direct exec %s: recorded bucket %s (%d operands, %d runner "
                "operands, %d epilogue copies, %d outputs)",
                self.owner.name,
                key[2:],
                len(args),
                entry.n_in + len(entry.consts),
                len(entry.copies),
                len(entry.out_items),
            )
        elif type(entry) is _MultiEntry:
            logger.info(
                "direct exec %s: recorded multi-leaf bucket %s (%d leaves, %d operands)",
                self.owner.name,
                key[2:],
                len(entry.steps),
                len(args),
            )
        else:
            stats["unsupported"] += 1
            logger.warning(
                "direct exec %s: bucket %s takes the normal call path: %s",
                self.owner.name,
                key[2:],
                entry.reason,
            )
        return result

    @staticmethod
    def _build(args, leaf_calls, copies, versions, result, bad, *, allow_held: bool = False) -> Any:
        if bad:
            return _Unsupported(", ".join(sorted(set(bad))))
        if len(leaf_calls) != 1:
            if len(leaf_calls) > 1 and (
                envs.VLLM_TPU_DIRECT_EXEC_SNAPSHOT or getattr(envs, "VLLM_TPU_DIRECT_EXEC_AOT_FIX", False)
            ):
                return _MultiEntry.build(
                    args, leaf_calls, copies, versions, result, bad, allow_held=allow_held
                )
            return _Unsupported(f"{len(leaf_calls)} executable calls, need 1")
        exe, a, k, outs = leaf_calls[0]
        runner = getattr(exe, "_fast_runner", None)
        if runner is None or k.get("output_shapes"):
            return _Unsupported("executable has no fast runner for this call")
        if not isinstance(outs, (list, tuple)):
            return _Unsupported(f"runner returned {type(outs).__name__}")
        boxed = len(a) == 1 and type(a[0]) is list
        operands = a[0] if boxed else a
        arg_pos: dict[int, int] = {}
        dups = []
        for i, x in enumerate(args):
            if isinstance(x, torch.Tensor):
                j = arg_pos.setdefault(id(x), i)
                if j != i:
                    dups.append((i, j))
        out_pos: dict[int, int] = {}
        for i, x in enumerate(outs):
            if isinstance(x, torch.Tensor):
                out_pos.setdefault(id(x), i)
        take_idx = []
        consts = []
        held_versions = []
        for p, x in enumerate(operands):
            if isinstance(x, torch.Tensor):
                if _is_unsafe_storage_view(x):
                    return _Unsupported(f"runner operand {p} is a storage view")
                i = arg_pos.get(id(x))
                if i is None:
                    if allow_held:
                        consts.append((p, x))
                        held_versions.append((x, getattr(x, "_version", 0)))
                        continue
                    return _Unsupported(f"runner operand {p} is not a call argument")
                take_idx.append(i)
            elif type(x) in _CONSTANT_TYPES:
                consts.append((p, x))
            else:
                return _Unsupported(f"runner operand {p} is a {type(x).__name__}")
        copy_pairs = []
        for dst, src, extra, n_leaf in copies:
            ai = arg_pos.get(id(dst))
            oi = out_pos.get(id(src)) if isinstance(src, torch.Tensor) else None
            if extra or n_leaf != 1 or ai is None or oi is None:
                return _Unsupported("copy_ outside the runner-output epilogue")
            copy_pairs.append((ai, oi))
        copied = {ai for ai, _ in copy_pairs}
        fed = set(take_idx)
        for i, v in versions.items():
            if args[i]._version != v and i not in copied and i not in fed:
                return _Unsupported(f"argument {i} changed in place outside the runner")
        if isinstance(result, torch.Tensor):
            out_kind, items = None, [result]
        elif type(result) in (tuple, list):
            out_kind, items = type(result), list(result)
        else:
            return _Unsupported(f"result is a {type(result).__name__}")
        out_items = []
        marks = []

        def item(x, pos, top):
            if isinstance(x, torch.Tensor):
                if id(x) in out_pos:
                    it = (0, out_pos[id(x)])
                elif id(x) in arg_pos:
                    it = (1, arg_pos[id(x)])
                else:
                    return f"output {pos} is neither a runner output nor an argument"
                extra_attrs = set(x.__dict__) - {_MARK_ATTR}
                if extra_attrs:
                    return f"output {pos} carries {sorted(extra_attrs)}"
                if _MARK_ATTR in x.__dict__:
                    if not top:
                        return f"output {pos} is a nested marked tensor"
                    marks.append((pos, frozenset(getattr(x, _MARK_ATTR))))
                return it
            if type(x) in _CONSTANT_TYPES:
                return (2, x)
            if type(x) in (tuple, list):
                # A nested tuple/list of outputs (e.g. the fold's record).
                sub = []
                for j, y in enumerate(x):
                    r = item(y, f"{pos}.{j}", False)
                    if type(r) is str:
                        return r
                    sub.append(r)
                return (3, (type(x), tuple(sub)))
            return f"output {pos} is a {type(x).__name__}"

        for pos, x in enumerate(items):
            r = item(x, pos, True)
            if type(r) is str:
                return _Unsupported(r)
            out_items.append(r)
        e = _Entry()
        e.runner = runner
        e.boxed = boxed
        e.n_in = len(take_idx)
        e.take = operator.itemgetter(*take_idx) if take_idx else None
        e.consts = consts
        e.ints = [(i, x) for i, x in enumerate(args) if type(x) in (int, bool, float)]
        e.dups = dups
        e.copies = copy_pairs
        e.out_kind = out_kind
        e.out_items = out_items
        e.marks = marks
        e.flat = not boxed and not consts and len(take_idx) > 1
        e.take_idx = tuple(take_idx)
        e.held_versions = tuple(held_versions)
        return e



class _MultiEntry:
    """One bucket's multi-leaf record (when a compiled subgraph runs >1 leaf executables)."""

    __slots__ = (
        "steps",
        "ints",
        "dups",
        "out_kind",
        "out_items",
        "marks",
        "held_versions",
    )

    @staticmethod
    def _rebuild_multi(spec: tuple, step_outs: list, args: Any) -> Any:
        typ, sub = spec
        items = []
        for kind, idx in sub:
            if kind == 0:
                s_i, o_i = idx
                items.append(step_outs[s_i][o_i])
            elif kind == 1:
                items.append(args[idx])
            elif kind == 2:
                items.append(idx)
            else:
                items.append(_MultiEntry._rebuild_multi(idx, step_outs, args))
        return typ(items)

    @staticmethod
    def build(args, leaf_calls, copies, versions, result, bad, *, allow_held: bool = False) -> Any:
        if bad:
            return _Unsupported(", ".join(sorted(set(bad))))
        arg_pos: dict[int, int] = {}
        dups = []
        for i, x in enumerate(args):
            if isinstance(x, torch.Tensor):
                j = arg_pos.setdefault(id(x), i)
                if j != i:
                    dups.append((i, j))

        prior_outs: dict[int, tuple[int, int]] = {}
        held_versions = []
        fed_args: set[int] = set()
        copied_args: set[int] = set()
        steps = []

        copies_by_step: dict[int, list[tuple[Any, Any]]] = {}
        for dst, src, extra, n_leaf in copies:
            if extra or n_leaf < 1 or n_leaf > len(leaf_calls):
                return _Unsupported("copy_ outside valid leaf step epilogue")
            copies_by_step.setdefault(n_leaf - 1, []).append((dst, src))

        for s_idx, (exe, a, k, outs) in enumerate(leaf_calls):
            runner = getattr(exe, "_fast_runner", None)
            if runner is None or k.get("output_shapes"):
                return _Unsupported(f"step {s_idx} executable has no fast runner")
            if not isinstance(outs, (list, tuple)):
                return _Unsupported(f"step {s_idx} runner returned {type(outs).__name__}")
            boxed = len(a) == 1 and type(a[0]) is list
            operands = a[0] if boxed else a
            op_specs = []
            for p, x in enumerate(operands):
                if isinstance(x, torch.Tensor):
                    if id(x) in prior_outs:
                        op_specs.append(("o", *prior_outs[id(x)]))
                    elif id(x) in arg_pos:
                        if _is_unsafe_storage_view(x):
                            return _Unsupported(f"step {s_idx} operand {p} is a storage view")
                        ai = arg_pos[id(x)]
                        op_specs.append(("a", ai))
                        fed_args.add(ai)
                    elif allow_held:
                        op_specs.append(("h", x))
                        held_versions.append((x, getattr(x, "_version", 0)))
                    else:
                        return _Unsupported(
                            f"step {s_idx} operand {p} is neither an argument nor prior output"
                        )
                elif type(x) in _CONSTANT_TYPES:
                    op_specs.append(("v", x))
                else:
                    return _Unsupported(f"step {s_idx} operand {p} is a {type(x).__name__}")

            for oi, t in enumerate(outs):
                if isinstance(t, torch.Tensor):
                    prior_outs[id(t)] = (s_idx, oi)

            step_copies = []
            for dst, src in copies_by_step.get(s_idx, ()):
                ai = arg_pos.get(id(dst))
                src_ref = prior_outs.get(id(src)) if isinstance(src, torch.Tensor) else None
                if ai is None or src_ref is None:
                    return _Unsupported("multi-leaf copy_ source/dest unresolvable")
                step_copies.append((ai, src_ref))
                copied_args.add(ai)

            steps.append((runner, boxed, tuple(op_specs), tuple(step_copies)))

        for i, v in versions.items():
            if args[i]._version != v and i not in copied_args and i not in fed_args:
                return _Unsupported(f"argument {i} changed in place outside runners")

        if isinstance(result, torch.Tensor):
            out_kind, items = None, [result]
        elif type(result) in (tuple, list):
            out_kind, items = type(result), list(result)
        else:
            return _Unsupported(f"result is a {type(result).__name__}")

        marks = []

        def resolve_out(x, pos, top):
            if isinstance(x, torch.Tensor):
                if id(x) in prior_outs:
                    it = (0, prior_outs[id(x)])
                elif id(x) in arg_pos:
                    it = (1, arg_pos[id(x)])
                else:
                    return f"output {pos} is neither a runner output nor an argument"
                extra_attrs = set(x.__dict__) - {_MARK_ATTR}
                if extra_attrs:
                    return f"output {pos} carries {sorted(extra_attrs)}"
                if _MARK_ATTR in x.__dict__:
                    if not top:
                        return f"output {pos} is a nested marked tensor"
                    marks.append((pos, frozenset(getattr(x, _MARK_ATTR))))
                return it
            if type(x) in _CONSTANT_TYPES:
                return (2, x)
            if type(x) in (tuple, list):
                sub = []
                for j, y in enumerate(x):
                    r = resolve_out(y, f"{pos}.{j}", False)
                    if type(r) is str:
                        return r
                    sub.append(r)
                return (3, (type(x), tuple(sub)))
            return f"output {pos} is a {type(x).__name__}"

        out_items = []
        for pos, x in enumerate(items):
            r = resolve_out(x, pos, True)
            if type(r) is str:
                return _Unsupported(r)
            out_items.append(r)

        e = _MultiEntry()
        e.steps = tuple(steps)
        e.ints = tuple((i, x) for i, x in enumerate(args) if type(x) in (int, bool, float))
        e.dups = tuple(dups)
        e.out_kind = out_kind
        e.out_items = tuple(out_items)
        e.marks = tuple(marks)
        e.held_versions = tuple(held_versions)
        return e

    def call(self, args: tuple) -> Any:
        for x, hv in self.held_versions:
            if getattr(x, "_version", 0) != hv:
                return None
        for i, v in self.ints:
            if args[i] != v:
                return None
        for i, j in self.dups:
            if args[i] is not args[j]:
                return None
        step_outs: list[Any] = []
        for runner, boxed, op_specs, step_copies in self.steps:
            ops = [
                step_outs[spec[1]][spec[2]]
                if spec[0] == "o"
                else (args[spec[1]] if spec[0] == "a" else spec[1])
                for spec in op_specs
            ]
            outs = runner((ops,)) if boxed else runner(tuple(ops))
            step_outs.append(outs)
            for ai, (s_src, o_src) in step_copies:
                args[ai].copy_(step_outs[s_src][o_src])
        items = []
        for kind, idx in self.out_items:
            if kind == 0:
                items.append(step_outs[idx[0]][idx[1]])
            elif kind == 1:
                items.append(args[idx])
            elif kind == 2:
                items.append(idx)
            else:
                items.append(_MultiEntry._rebuild_multi(idx, step_outs, args))
        for pos, dims in self.marks:
            t = items[pos]
            if hasattr(t, _MARK_ATTR):
                getattr(t, _MARK_ATTR).update(dims)
            else:
                setattr(t, _MARK_ATTR, set(dims))
        if self.out_kind is tuple:
            return tuple(items)
        if self.out_kind is list:
            return items
        return items[0]


class DirectExec:
    """Calls a ``support_torch_compile`` module through its recorded executables.

    Called with the module's own arguments. Before the module has an AOT-compiled
    function, or while anything the decorator checks per call is set, it calls the
    module normally.

    With ``snapshot`` (VLLM_TPU_DIRECT_EXEC_SNAPSHOT) a bucket whose runner
    operands are all either tensors of the call's own arguments or tensors held
    by the module tree also skips the Dynamo bytecode: see `_Snapshot`.
    """

    def __init__(self, program: Any, name: str, snapshot: bool = False) -> None:
        self.program = program
        self.name = name
        self.snapshot = snapshot
        self.stats = {
            "direct": 0,
            "record": 0,
            "fallback": 0,
            "unsupported": 0,
            "module": 0,
            "snapshot": 0,
            "snapshot_miss": 0,
        }
        self.fallback_reasons: dict[str, int] = {}
        self._logged_fallbacks: set[str] = set()
        self._fn_obj: Any = None
        self._fn: Any = None
        self._bid = ""
        self._skip_decorator = False
        self._interceptor: _Interceptor | None = None
        self._extra_interceptors: list[tuple[str, _Interceptor]] = []
        self._active_capture: list | None = None
        self._snaps: dict[tuple, Any] = {}
        self._snap_seen: dict[tuple, Any] = {}
        self._tree: _ModuleTree | None = None
        _DIRECT_EXECS[id(self)] = self

    def _note_fallback(self, reason: str, fn_obj: Any = None) -> None:
        self.stats["module"] += 1
        self.fallback_reasons[reason] = self.fallback_reasons.get(reason, 0) + 1
        if getattr(envs, "VLLM_TPU_DIRECT_EXEC_AOT_FIX", False) and (
            self.stats["module"] >= 2 and reason not in self._logged_fallbacks
        ):
            self._logged_fallbacks.add(reason)
            prog = self.program
            logger.warning(
                "direct exec %s: module fallback (%s) [aot_fn=%s, bytecode=%s, "
                "guard_check=%s, do_not_compile=%s, module_calls=%d]",
                self.name,
                reason,
                prog.__dict__.get("aot_compiled_fn") is not None,
                prog.__dict__.get("_compiled_bytecode") is not None,
                getattr(fn_obj, "_guard_check_enabled", None),
                getattr(prog, "do_not_compile", None),
                self.stats["module"],
            )

    def _resolve_bytecode_target(self, prog: Any, bc: Any) -> tuple[Any, str] | None:
        """VLLM_TPU_DIRECT_EXEC_AOT_FIX: resolve bytecode-hook target when
        `aot_compiled_fn` is absent (`VLLM_USE_AOT_COMPILE=0` / `VLLM_DISABLE_COMPILE_CACHE=1`)."""
        orig_fn = getattr(type(prog), "forward", None)
        if orig_fn is None:
            orig_fn = getattr(prog, "forward", None)
        g = getattr(orig_fn, "__globals__", None)
        if g is None or bc is None:
            return None
        cands = [
            n
            for n in getattr(bc, "co_names", ())
            if n.startswith("__compiled_fn_") and callable(g.get(n))
        ]
        if not cands:
            return None
        if len(cands) > 1 and not envs.VLLM_TPU_DIRECT_EXEC_SNAPSHOT:
            return None
        bid = cands[0] if len(cands) == 1 else tuple(cands)
        raw_closure = getattr(orig_fn, "__closure__", None)
        n_free = len(getattr(bc, "co_freevars", ()) or ())
        closure = (
            raw_closure
            if (n_free > 0 and raw_closure is not None and len(raw_closure) == n_free)
            else None
        )
        fn = types.FunctionType(
            bc,
            g,
            getattr(orig_fn, "__name__", "forward"),
            getattr(orig_fn, "__defaults__", None),
            closure,
        )
        kwdefs = getattr(orig_fn, "__kwdefaults__", None)
        if kwdefs:
            fn.__kwdefaults__ = kwdefs
        return fn, bid

    def _install_bytecode(self, prog: Any, bc: Any, fn: Any, bid: Any) -> None:
        self._fn_obj = bc
        self._fn = fn
        self._snaps, self._snap_seen, self._tree = {}, {}, None
        g = fn.__globals__
        bids = (bid,) if isinstance(bid, str) else tuple(bid)
        self._bid = bids[0]
        self._extra_interceptors = []
        for idx, b_name in enumerate(bids):
            orig = g[b_name]
            if isinstance(orig, _Interceptor):
                orig = orig.orig
            ic = g[b_name] = _Interceptor(orig, self)
            ic._bid_name = b_name
            if idx == 0:
                self._interceptor = ic
            else:
                self._extra_interceptors.append((b_name, ic))
        cc = self.program.vllm_config.compilation_config
        mode = getattr(cc, "cudagraph_mode", None)
        partition = bool(
            mode is not None
            and mode.has_piecewise_cudagraphs()
            and getattr(cc, "use_inductor_graph_partition", False)
        )
        self._skip_decorator = not partition
        logger.info(
            "direct exec %s: installed on bytecode global %s (decorator %s)",
            self.name,
            bid,
            "skipped" if self._skip_decorator else "kept",
        )

    def _install(self, fn_obj: Any) -> None:
        self._fn_obj = fn_obj
        self._fn = fn_obj.fn
        self._snaps, self._snap_seen, self._tree = {}, {}, None
        self._extra_interceptors = []
        g = fn_obj.fn.__globals__
        bid = self._bid = fn_obj._artifacts.backend_id
        orig = g[bid]
        if isinstance(orig, _Interceptor):
            orig = orig.orig
        self._interceptor = g[bid] = _Interceptor(orig, self)
        self._interceptor._bid_name = bid
        cc = self.program.vllm_config.compilation_config
        mode = getattr(cc, "cudagraph_mode", None)
        # The decorator enters maybe_use_cudagraph_partition_wrapper around the
        # call; it does something only in this configuration.
        partition = bool(
            mode is not None
            and mode.has_piecewise_cudagraphs()
            and getattr(cc, "use_inductor_graph_partition", False)
        )
        self._skip_decorator = not partition
        if (
            getattr(envs, "VLLM_TPU_DIRECT_EXEC_AOT_FIX", False)
            and getattr(fn_obj, "_guard_check_enabled", False)
            and not getattr(
                getattr(cc, "dynamic_shapes_config", None), "evaluate_guards", True
            )
            and hasattr(fn_obj, "disable_guard_check")
        ):
            fn_obj.disable_guard_check()
            logger.info(
                "direct exec %s: VLLM_TPU_DIRECT_EXEC_AOT_FIX disabled AOT guard check on %s",
                self.name,
                bid,
            )
        logger.info(
            "direct exec %s: installed on %s (decorator %s)",
            self.name,
            bid,
            "skipped" if self._skip_decorator else "kept",
        )

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        prog = self.program
        if getattr(prog, "do_not_compile", False):
            self._note_fallback("do_not_compile")
            return prog(*args, **kwargs)
        fn_obj = prog.__dict__.get("aot_compiled_fn")
        is_bytecode = False
        if fn_obj is None:
            if getattr(envs, "VLLM_TPU_DIRECT_EXEC_AOT_FIX", False):
                bc = prog.__dict__.get("_compiled_bytecode")
                if bc is not None:
                    if bc is not self._fn_obj:
                        resolved = self._resolve_bytecode_target(prog, bc)
                        if resolved is None:
                            self._note_fallback("no_bytecode_backend_id")
                            return prog(*args, **kwargs)
                        fn, bid = resolved
                        self._install_bytecode(prog, bc, fn, bid)
                    is_bytecode = True
                else:
                    self._note_fallback("no_aot_or_bytecode")
                    return prog(*args, **kwargs)
            else:
                self._note_fallback("no_aot_compiled_fn")
                return prog(*args, **kwargs)
        elif fn_obj is not self._fn_obj:
            self._install(fn_obj)
        g_ns = self._fn.__globals__
        for b_name, ic_obj in ((self._bid, self._interceptor), *self._extra_interceptors):
            if ic_obj is not None and g_ns.get(b_name) is not ic_obj:
                cur = g_ns[b_name]
                if isinstance(cur, _Interceptor):  # another DirectExec's
                    cur = cur.orig
                if cur is not ic_obj.orig:
                    ic_obj.orig, ic_obj.entries, ic_obj.k0 = cur, {}, None
                    self._snaps, self._snap_seen = {}, {}
                g_ns[b_name] = ic_obj
        if not self._skip_decorator:
            self._note_fallback("partition_decorator", fn_obj)
            return prog(*args, **kwargs)
        if not is_bytecode and getattr(fn_obj, "_guard_check_enabled", False):
            if (
                getattr(envs, "VLLM_TPU_DIRECT_EXEC_AOT_FIX", False)
                and not getattr(
                    getattr(
                        getattr(prog, "vllm_config", None),
                        "compilation_config",
                        None,
                    ),
                    "evaluate_guards",
                    False,
                )
                and not getattr(
                    getattr(
                        getattr(
                            getattr(prog, "vllm_config", None),
                            "compilation_config",
                            None,
                        ),
                        "dynamic_shapes_config",
                        None,
                    ),
                    "evaluate_guards",
                    True,
                )
                and hasattr(fn_obj, "disable_guard_check")
            ):
                fn_obj.disable_guard_check()
            else:
                self._note_fallback("guard_check_enabled", fn_obj)
                return prog(*args, **kwargs)
        if torch.compiler.is_compiling():
            self._note_fallback("is_compiling", fn_obj)
            return prog(*args, **kwargs)
        if _skip_compiled():
            self._note_fallback("skip_compiled", fn_obj)
            return prog(*args, **kwargs)
        if self.snapshot:
            return self._snapshot_call(prog, args, kwargs)
        return self._fn(prog, *args, **kwargs)

    def _snapshot_call(self, prog: Any, args: tuple, kwargs: dict) -> Any:
        try:
            sig, flat, _, _ = _flatten(args, kwargs)
            snap = self._snaps.get(sig)
        except TypeError:
            return self._fn(prog, *args, **kwargs)
        if type(snap) in (_Snapshot, _MultiSnapshot):
            out = snap.call(flat)
            if out is not None:
                self.stats["snapshot"] += 1
                return out
            self.stats["snapshot_miss"] += 1
            return self._fn(prog, *args, **kwargs)
        if snap is not None:
            return self._fn(prog, *args, **kwargs)
        # Not built yet: watch this call's bytecode arguments.
        ic = self._interceptor
        assert ic is not None
        cap: list = []
        owner_cap: list = []
        ic.capture = cap
        ic.last_result = None
        self._active_capture = owner_cap
        # One walk of the module tree per install, redone when any of its dicts
        # changed since (the walk would be stale).
        tree = self._tree
        if tree is None or tree.versions() != tree.walked:
            tree = self._tree = _ModuleTree(prog)
        before = tree.walked
        try:
            out = self._fn(prog, *args, **kwargs)
        finally:
            ic.capture = None
            last_res = ic.last_result
            ic.last_result = None
            self._active_capture = None
        self._observe(sig, flat, cap, tree, before, out, last_res, owner_cap)
        return out

    def _observe(self, sig, flat, cap, tree, before, out=None, last_res=None, owner_cap=None) -> None:
        """Two calls of one call signature, seen through the interceptor, make
        a snapshot when every runner operand resolves the same way in both."""
        ic = self._interceptor
        ocap = owner_cap if owner_cap else (
            [(ic, k, ba, last_res) for (k, ba) in cap] if cap else []
        )
        if not ocap:
            return self._snap_unsupported(sig, "0 backend calls")
        single_fast = (
            len(ocap) == 1
            and ocap[0][0] is ic
            and type(ic.entries.get(ocap[0][1])) is _Entry
        )
        if not single_fast:
            if not envs.VLLM_TPU_DIRECT_EXEC_SNAPSHOT:
                if len(ocap) != 1:
                    return self._snap_unsupported(sig, f"{len(ocap)} backend calls")
                return self._snap_unsupported(sig, "the bucket has no direct record")
            if tree.versions() != before:
                return self._snap_unsupported(sig, "the call changed module state")
            built = _MultiSnapshot.build(ocap, flat, tree, sig, out)
            if type(built) is _Unsupported:
                return self._snap_unsupported(sig, built.reason)
            prev = self._snap_seen.get(sig)
            if prev is None:
                self._snap_seen[sig] = built
                return None
            del self._snap_seen[sig]
            if prev.identity() != built.identity():
                return self._snap_unsupported(sig, "a held operand changed between calls")
            self._snaps[sig] = built
            logger.info(
                "direct exec %s: multi-snapshot (%d backend calls, %d leaf steps; "
                "%d guarded dicts, %d guarded list slots)",
                self.name,
                len(ocap),
                len(built.leaf_steps),
                len(built.dicts),
                len(built.elems),
            )
            return None
        key, bc_args = ocap[0][1], ocap[0][2]
        entry = ic.entries.get(key)
        if type(entry) is not _Entry:
            return self._snap_unsupported(sig, "the bucket has no direct record")
        if tree.versions() != before:
            return self._snap_unsupported(sig, "the call changed module state")
        built = _Snapshot.build(entry, bc_args, flat, tree, sig)
        if type(built) is _Unsupported:
            return self._snap_unsupported(sig, built.reason)
        if out is not last_res:
            if (
                isinstance(last_res, (tuple, list))
                and len(last_res) == 1
                and out is last_res[0]
            ):
                built.out_kind = None
            elif (
                isinstance(out, (tuple, list))
                and type(out) is type(last_res)
                and len(out) == len(last_res)
                and all(a is b for a, b in zip(out, last_res))
            ):
                pass
            else:
                return self._snap_unsupported(sig, "outer function reshaped backend output")
        prev = self._snap_seen.get(sig)
        if prev is None:
            self._snap_seen[sig] = built
            return None
        del self._snap_seen[sig]
        if prev.identity() != built.identity():
            return self._snap_unsupported(sig, "a held operand changed between calls")
        self._snaps[sig] = built
        logger.info(
            "direct exec %s: snapshot for bucket %s (%d runner operands: %d from "
            "the call, %d from attn_metadata, %d held; %d guarded dicts, "
            "%d guarded list slots)",
            self.name,
            key[2:],
            len(built.template),
            len(built.dyn),
            len(built.md_dyn),
            len(built.template) - len(built.dyn) - len(built.md_dyn) - len(entry.consts),
            len(built.dicts),
            len(built.elems),
        )
        return None

    def _snap_unsupported(self, sig, reason: str) -> None:
        self._snaps[sig] = _Unsupported(reason)
        self._snap_seen.pop(sig, None)
        logger.warning(
            "direct exec %s: no snapshot for this call shape, the bytecode "
            "gathers the operands: %s",
            self.name,
            reason,
        )


_FC: Any = None


def _skip_compiled() -> bool:
    """The decorator's per-call `skip_compiled` check."""
    global _FC
    if _FC is None:
        from vllm import forward_context

        _FC = forward_context
    return (
        _FC.is_forward_context_available() and _FC.get_forward_context().skip_compiled
    )


# --------------------------------------------------------------------------
# Call signatures shared by the snapshot and by DirectCall.


def _is_unsafe_storage_view(t: Any) -> bool:
    """Return True if *t* aliases a non-zero offset or smaller slice of a base tensor."""
    so_fn = getattr(t, "storage_offset", None)
    if callable(so_fn) and so_fn() != 0:
        return True
    base = getattr(t, "_base", None)
    if base is not None:
        numel_fn = getattr(t, "numel", None)
        b_numel_fn = getattr(base, "numel", None)
        if callable(numel_fn) and callable(b_numel_fn) and int(numel_fn()) < int(b_numel_fn()):
            return True
    return False

_TENSOR = object()


def _flatten(args: tuple, kwargs: dict, unmark: bool = False):
    """(signature, tensors, args', kwargs') of one call.

    The signature holds every non-tensor value (it raises TypeError when one is
    unhashable), the structure of top-level lists and tuples, the shape of
    every tensor and the grad mode. The tensors are in argument order, list
    elements in place. With ``unmark``, top-level tensors carrying a Dynamo
    dynamic-dim mark are replaced by a view in args'/kwargs' and in the tensor
    list, exactly as ``_static_shape_args`` does (so the record can match the
    executable's operands by identity)."""
    sig: list = [torch.is_grad_enabled()]
    flat: list = []
    rargs = list(args) if unmark else args
    rkwargs = dict(kwargs) if unmark else kwargs

    def one(a, top):
        if isinstance(a, torch.Tensor):
            if unmark and top and getattr(a, "_dynamo_dynamic_indices", None):
                a = a[:]
            flat.append(a)
            sig.append(a.shape)
            return a
        if top and type(a) in (list, tuple):
            sig.append((type(a), len(a)))
            for x in a:
                one(x, False)
            return a
        if isinstance(a, (list, tuple, dict, set)):
            raise TypeError("nested container")
        sig.append(a)
        return a

    for i, a in enumerate(args):
        v = one(a, True)
        if unmark:
            rargs[i] = v
    for k, a in kwargs.items():
        sig.append(k)
        v = one(a, True)
        if unmark:
            rkwargs[k] = v
    t = tuple(sig)
    hash(t)
    return t, flat, rargs, rkwargs


# --------------------------------------------------------------------------
# VLLM_TPU_DIRECT_EXEC_SNAPSHOT: skip the bytecode too.


class _ModuleTree:
    """Where each tensor held by a module tree lives, and the containers that
    guard it: a tensor is reached through ``_modules`` / ``__dict__`` /
    ``_parameters`` / ``_buffers`` dicts (guarded by their version tag, which
    changes on any assignment) and list slots (guarded by identity). Plain
    objects and lists/tuples directly in a module's ``__dict__`` are walked one
    level deep."""

    def __init__(self, root: Any) -> None:
        from torch import nn

        self.held: dict[int, list] = {}  # id(tensor) -> [(kind, container, key)]
        self.parents: dict[int, list] = {}  # id(node) -> [(dict, parent node)]
        self.dicts: dict[int, dict] = {}
        nodes = [root]
        seen = {id(root)}

        def add(t, guard):
            self.held.setdefault(id(t), []).append(guard)

        def edge(child, d, parent):
            self.parents.setdefault(id(child), []).append((d, parent))
            self.dicts[id(d)] = d
            if id(child) not in seen:
                seen.add(id(child))
                nodes.append(child)

        while nodes:
            node = nodes.pop()
            if isinstance(node, nn.Module):
                for name in ("_parameters", "_buffers"):
                    d = node.__dict__.get(name) or {}
                    for k, t in d.items():
                        if isinstance(t, torch.Tensor):
                            add(t, ("d", d, node))
                for k, m in (node.__dict__.get("_modules") or {}).items():
                    if m is not None:
                        edge(m, node._modules, node)
                plain = node.__dict__
                deep = True
            else:
                plain = getattr(node, "__dict__", None) or {}
                deep = False
            for k, v in plain.items():
                if isinstance(v, torch.Tensor):
                    add(v, ("d", plain, node))
                elif isinstance(v, (list, tuple)):
                    for j, x in enumerate(v):
                        if isinstance(x, torch.Tensor):
                            add(x, ("l", v, j, plain, node))
                elif (
                    deep
                    and not isinstance(v, nn.Module)
                    and type(v).__module__.startswith("vllm_torchtpu")
                    and hasattr(v, "__dict__")
                ):
                    edge(v, plain, node)
        self.walked = self.versions()

    def versions(self) -> tuple:
        from torch._C._dynamo.guards import dict_version

        return tuple(dict_version(d) for d in self.dicts.values())

    def guards_for(self, t: torch.Tensor) -> tuple[list, list] | None:
        """The dicts and list slots whose change could replace `t` on its way
        from the root, over every path; None when `t` is not held."""
        places = self.held.get(id(t))
        if not places:
            return None
        dicts: dict[int, dict] = {}
        elems = []
        todo = []
        for p in places:
            if p[0] == "d":
                dicts[id(p[1])] = p[1]
                todo.append(p[2])
            else:
                _, lst, j, owner_dict, node = p
                if isinstance(lst, list):
                    elems.append((lst, j, t))
                dicts[id(owner_dict)] = owner_dict
                todo.append(node)
        seen = set()
        while todo:
            node = todo.pop()
            if id(node) in seen:
                continue
            seen.add(id(node))
            for d, parent in self.parents.get(id(node), ()):
                dicts[id(d)] = d
                todo.append(parent)
        return list(dicts.values()), elems


def _get_attn_metadata() -> Any:
    """Current forward context's `attn_metadata`, or None when unavailable."""
    global _FC
    if _FC is None:
        from vllm import forward_context

        _FC = forward_context
    if not _FC.is_forward_context_available():
        return None
    return _FC.get_forward_context().attn_metadata


def _iter_obj_attrs(obj: Any):
    """Yield `(attr, val)` for dict and slotted attributes of `obj`."""
    d = getattr(obj, "__dict__", None)
    if isinstance(d, dict):
        yield from d.items()
    for cls in type(obj).__mro__:
        slots = cls.__dict__.get("__slots__")
        if not slots:
            continue
        if isinstance(slots, str):
            slots = (slots,)
        for s in slots:
            if s == "__dict__":
                continue
            try:
                yield s, getattr(obj, s)
            except AttributeError:
                pass


def _index_attn_metadata(md: Any) -> dict[int, list[tuple]]:
    """Map `id(tensor) -> [spec, ...]` over `get_forward_context().attn_metadata`.

    Deduplicates repeated layer entries pointing to the same metadata object
    and records all distinct metadata specs sharing a tensor so `_Snapshot.call`
    verifies cross-group alias stability.
    """
    out: dict[int, list[tuple]] = {}
    if md is None:
        return out
    if isinstance(md, dict):
        seen_meta: set[int] = set()
        for layer_name, meta in md.items():
            if isinstance(meta, torch.Tensor):
                out.setdefault(id(meta), []).append(("md", layer_name, None, None))
                continue
            if meta is None or id(meta) in seen_meta:
                continue
            seen_meta.add(id(meta))
            for attr, val in _iter_obj_attrs(meta):
                if isinstance(val, torch.Tensor):
                    out.setdefault(id(val), []).append(("ma", layer_name, attr, None))
                elif isinstance(val, (list, tuple)):
                    for k, elem in enumerate(val):
                        if isinstance(elem, torch.Tensor):
                            out.setdefault(id(elem), []).append(
                                ("mi", layer_name, attr, k)
                            )
    else:
        for attr, val in _iter_obj_attrs(md):
            if isinstance(val, torch.Tensor):
                out.setdefault(id(val), []).append(("sa", attr, None, None))
            elif isinstance(val, (list, tuple)):
                for k, elem in enumerate(val):
                    if isinstance(elem, torch.Tensor):
                        out.setdefault(id(elem), []).append(("si", attr, k, None))
    return out


def _read_md_spec(md: Any, spec: tuple) -> Any:
    """Read one tensor from `md` according to `spec`, or None on lookup miss."""
    kind, k1, k2, k3 = spec
    if kind == "md":
        return md.get(k1) if isinstance(md, dict) else None
    if kind == "ma":
        if not isinstance(md, dict):
            return None
        meta = md.get(k1)
        return None if meta is None else getattr(meta, k2, None)
    if kind == "mi":
        if not isinstance(md, dict):
            return None
        meta = md.get(k1)
        seq = None if meta is None else getattr(meta, k2, None)
        return seq[k3] if isinstance(seq, (list, tuple)) and k3 < len(seq) else None
    if kind == "sa":
        return getattr(md, k1, None)
    if kind == "si":
        seq = getattr(md, k1, None)
        return seq[k2] if isinstance(seq, (list, tuple)) and k2 < len(seq) else None
    return None


class _Snapshot:
    """One call signature's runner operands without the bytecode: a template
    of the operands with the held tensors and constants in place, the slots
    filled from the call's own tensors and `attn_metadata`, and the guards
    proving the held ones are still what the bytecode would read (dict version
    tags along every path from the module, identity of list slots, and
    shape/dtype/stride/device checks on `attn_metadata` tensors)."""

    __slots__ = (
        "runner",
        "boxed",
        "flat",
        "template",
        "dyn",
        "md_specs",
        "md_aliases",
        "md_dyn",
        "md_dups",
        "dicts",
        "versions",
        "elems",
        "n_unique",
        "copies",
        "out_kind",
        "out_items",
        "marks",
        "held_ids",
    )

    @staticmethod
    def build(entry: _Entry, bc_args: tuple, flat: list, tree: _ModuleTree, sig):
        from torch._C._dynamo.guards import dict_version

        call_pos: dict[int, int] = {}
        for j, t in enumerate(flat):
            call_pos.setdefault(id(t), j)
        attn_pos = _index_attn_metadata(_get_attn_metadata())
        md_spec_idx: dict[tuple, int] = {}
        md_specs: list[tuple[tuple, tuple]] = []
        md_aliases: list[tuple[int, tuple]] = []
        dicts: dict[int, dict] = {}
        elems: list = []
        held_ids = []

        def resolve(i):
            x = bc_args[i]
            j = call_pos.get(id(x))
            if j is not None:
                return ("c", j)
            specs = attn_pos.get(id(x))
            if specs and isinstance(x, torch.Tensor):
                spec = specs[0]
                meta = (tuple(x.shape), x.dtype, tuple(x.stride()), x.device)
                key = (spec, meta)
                idx = md_spec_idx.get(key)
                if idx is None:
                    idx = len(md_specs)
                    md_spec_idx[key] = idx
                    md_specs.append((spec, meta))
                    for extra in specs[1:]:
                        md_aliases.append((idx, extra))
                return ("m", idx)
            g = tree.guards_for(x)
            if g is None:
                return None
            for d in g[0]:
                dicts[id(d)] = d
            elems.extend(g[1])
            held_ids.append(id(x))
            return ("h", x)

        n_ops = entry.n_in + len(entry.consts)
        const_at = dict(entry.consts)
        template: list = [None] * n_ops
        dyn = []
        md_dyn = []
        it = iter(entry.take_idx)
        for p in range(n_ops):
            if p in const_at:
                template[p] = const_at[p]
                continue
            i = next(it)
            r = resolve(i)
            if r is None:
                x = bc_args[i]
                return _Unsupported(
                    f"operand {i} ({tuple(x.shape)} {x.dtype}) is neither a call "
                    "argument, attn_metadata tensor, nor held by the module tree"
                )
            if r[0] == "c":
                dyn.append((p, r[1]))
            elif r[0] == "m":
                md_dyn.append((p, r[1]))
            else:
                template[p] = r[1]
        # Integer operands of the bytecode must be fixed by the signature or by
        # shape-guarded attn_metadata tensors.
        sizes = {d for t in flat for d in t.shape}
        for _, meta in md_specs:
            sizes.update(meta[0])
        for i, v in entry.ints:
            if type(v) is not int or v not in sizes:
                return _Unsupported(f"bytecode integer operand {i}={v} not a call size")
        md_dups = []
        for i, j in entry.dups:
            if bc_args[i] is not bc_args[j]:
                return _Unsupported("duplicate operands differ")
            ri = resolve(i)
            rj = resolve(j)
            if ri is None or rj is None:
                return _Unsupported(f"duplicate operand ({i}, {j}) is not resolvable")
            if ri != rj and (ri[0] == "m" or rj[0] == "m"):
                md_dups.append((ri, rj))
        copies = []
        for ai, oi in entry.copies:
            r = resolve(ai)
            if r is None:
                return _Unsupported(f"mutated operand {ai} is not resolvable")
            copies.append((r, oi))
        out_items = []
        for kind, idx in entry.out_items:
            if kind == 3:
                return _Unsupported("nested outputs")
            if kind == 1:
                r = resolve(idx)
                if r is None:
                    return _Unsupported(f"returned operand {idx} is not resolvable")
                out_items.append((1, r))
            else:
                out_items.append((kind, idx))
        sn = _Snapshot()
        sn.runner = entry.runner
        sn.boxed = entry.boxed
        sn.flat = not entry.boxed and not entry.consts
        sn.template = template
        sn.dyn = dyn
        sn.md_specs = tuple(md_specs)
        sn.md_aliases = tuple(md_aliases)
        sn.md_dyn = tuple(md_dyn)
        sn.md_dups = tuple(md_dups)
        sn.dicts = list(dicts.values())
        sn.versions = tuple(dict_version(d) for d in sn.dicts)
        sn.elems = elems
        sn.n_unique = len({id(t) for t in flat})
        sn.copies = copies
        sn.out_kind = entry.out_kind
        sn.out_items = out_items
        sn.marks = entry.marks
        sn.held_ids = tuple(held_ids)
        return sn

    def identity(self) -> tuple:
        return (
            self.held_ids,
            tuple(self.dyn),
            self.md_specs,
            self.md_aliases,
            self.md_dyn,
            len(self.template),
        )

    def call(self, flat: list) -> Any:
        from torch._C._dynamo.guards import dict_version

        if tuple(map(dict_version, self.dicts)) != self.versions:
            return None
        for lst, j, t in self.elems:
            if len(lst) <= j or lst[j] is not t:
                return None
        if len({id(t) for t in flat}) != self.n_unique:
            return None
        md_vals: list[Any] = []
        if self.md_specs:
            md = _get_attn_metadata()
            if md is None:
                return None
            for spec, (exp_shape, exp_dtype, exp_stride, exp_device) in self.md_specs:
                t = _read_md_spec(md, spec)
                if (
                    not isinstance(t, torch.Tensor)
                    or tuple(t.shape) != exp_shape
                    or t.dtype != exp_dtype
                    or tuple(t.stride()) != exp_stride
                    or t.device != exp_device
                ):
                    return None
                md_vals.append(t)
            for m_i, extra_spec in self.md_aliases:
                if _read_md_spec(md, extra_spec) is not md_vals[m_i]:
                    return None
            for (ka, va), (kb, vb) in self.md_dups:
                ta = flat[va] if ka == "c" else (md_vals[va] if ka == "m" else va)
                tb = flat[vb] if kb == "c" else (md_vals[vb] if kb == "m" else vb)
                if ta is not tb:
                    return None
        ops = self.template.copy()
        for p, j in self.dyn:
            ops[p] = flat[j]
        for p, m_i in self.md_dyn:
            ops[p] = md_vals[m_i]
        if self.flat:
            outs = self.runner(tuple(ops))
        elif self.boxed:
            outs = self.runner((ops,))
        else:
            outs = self.runner(tuple(ops))
        for (kind, src), oi in self.copies:
            dst = flat[src] if kind == "c" else (md_vals[src] if kind == "m" else src)
            dst.copy_(outs[oi])
        items = []
        for kind, idx in self.out_items:
            if kind == 0:
                items.append(outs[idx])
            elif kind == 1:
                k, src = idx
                items.append(
                    flat[src] if k == "c" else (md_vals[src] if k == "m" else src)
                )
            else:
                items.append(idx)
        for pos, dims in self.marks:
            t = items[pos]
            if hasattr(t, _MARK_ATTR):
                getattr(t, _MARK_ATTR).update(dims)
            else:
                setattr(t, _MARK_ATTR, set(dims))
        if self.out_kind is tuple:
            return tuple(items)
        if self.out_kind is list:
            return items
        return items[0]




class _MultiSnapshot:
    """Multi-leaf / multi-backend snapshot bypassing Dynamo bytecode when
    `VLLM_TPU_DIRECT_EXEC_SNAPSHOT=1` sees >1 leaf executables or graph-broken
    `__compiled_fn_*` calls across one module invocation."""

    __slots__ = (
        "leaf_steps",
        "md_specs",
        "md_aliases",
        "md_dups",
        "dicts",
        "versions",
        "elems",
        "n_unique",
        "out_kind",
        "out_items",
        "marks",
        "held_ids",
        "step_sigs",
    )

    @staticmethod
    def build(ocap: list, flat: list, tree: _ModuleTree, sig, out: Any) -> Any:
        from torch._C._dynamo.guards import dict_version

        call_pos: dict[int, int] = {}
        for j, t in enumerate(flat):
            call_pos.setdefault(id(t), j)
        attn_pos = _index_attn_metadata(_get_attn_metadata())
        md_spec_idx: dict[tuple, int] = {}
        md_specs: list[tuple[tuple, tuple]] = []
        md_aliases: list[tuple[int, tuple]] = []
        dicts: dict[int, dict] = {}
        elems: list = []
        held_ids: list[int] = []
        md_dups = []
        prior_call_outs: dict[int, tuple[int, int]] = {}
        # Global sequential leaf steps built across all backend calls in ocap:
        # each leaf step = (runner, boxed, op_specs, leaf_copies)
        leaf_steps: list[tuple] = []
        step_sigs: list[tuple] = []

        def resolve_val(x):
            if id(x) in prior_call_outs:
                s_i, o_i = prior_call_outs[id(x)]
                return ("o", s_i, o_i)
            j = call_pos.get(id(x))
            if j is not None:
                return ("c", j)
            specs = attn_pos.get(id(x))
            if specs and isinstance(x, torch.Tensor):
                spec = specs[0]
                meta = (tuple(x.shape), x.dtype, tuple(x.stride()), x.device)
                key = (spec, meta)
                idx = md_spec_idx.get(key)
                if idx is None:
                    idx = len(md_specs)
                    md_spec_idx[key] = idx
                    md_specs.append((spec, meta))
                    for extra in specs[1:]:
                        md_aliases.append((idx, extra))
                return ("m", idx)
            g = tree.guards_for(x)
            if g is None:
                return None
            for d in g[0]:
                dicts[id(d)] = d
            elems.extend(g[1])
            held_ids.append(id(x))
            return ("h", x)

        last_entry_out_items = None
        last_entry_out_kind = None
        last_entry_marks: tuple = ()
        last_call_res = None

        for ic_obj, key, bc_args, cap_res in ocap:
            entry = ic_obj.entries.get(key)
            if type(entry) not in (_Entry, _MultiEntry):
                return _Unsupported("a backend call has no direct record")

            # Resolve each bc_arg referenced by this entry into a global spec:
            resolved_bc: dict[int, Any] = {}

            def res_arg(ai: int, _resolved_bc=resolved_bc, _bc_args=bc_args):
                if ai not in _resolved_bc:
                    r = resolve_val(_bc_args[ai])
                    _resolved_bc[ai] = r
                return _resolved_bc[ai]

            for i, j in entry.dups:
                if bc_args[i] is not bc_args[j]:
                    return _Unsupported("duplicate operands differ")
                ri, rj = res_arg(i), res_arg(j)
                if ri is None or rj is None:
                    return _Unsupported(f"duplicate operand ({i}, {j}) is not resolvable")
                if ri != rj and (ri[0] == "m" or rj[0] == "m"):
                    md_dups.append((ri, rj))

            base_step = len(leaf_steps)

            if type(entry) is _Entry:
                n_ops = entry.n_in + len(entry.consts)
                const_at = dict(entry.consts)
                op_specs: list[Any] = [None] * n_ops
                it = iter(entry.take_idx)
                for p in range(n_ops):
                    if p in const_at:
                        op_specs[p] = ("v", const_at[p])
                    else:
                        r = res_arg(next(it))
                        if r is None:
                            return _Unsupported(f"operand {p} is not resolvable")
                        op_specs[p] = r
                leaf_copies = []
                for ai, oi in entry.copies:
                    r = res_arg(ai)
                    if r is None:
                        return _Unsupported(f"mutated operand {ai} is not resolvable")
                    leaf_copies.append((r, (base_step, oi)))
                leaf_steps.append(
                    (entry.runner, entry.boxed, tuple(op_specs), tuple(leaf_copies))
                )
                step_sigs.append(tuple(op_specs))

                def map_out(it_spec, _base_step=base_step, _res_arg=res_arg):
                    k, idx = it_spec
                    if k == 0:
                        return (0, (_base_step, idx))
                    if k == 1:
                        r = _res_arg(idx)
                        return None if r is None else (1, r)
                    if k == 2:
                        return (2, idx)
                    typ, sub = idx
                    mapped = []
                    for sub_it in sub:
                        mr = map_out(sub_it)
                        if mr is None:
                            return None
                        mapped.append(mr)
                    return (3, (typ, tuple(mapped)))

            else:
                for local_s, (runner, boxed, op_specs_l, step_copies_l) in enumerate(entry.steps):
                    op_specs_g = []
                    for sp in op_specs_l:
                        if sp[0] == "o":
                            op_specs_g.append(("o", base_step + sp[1], sp[2]))
                        elif sp[0] == "a":
                            r = res_arg(sp[1])
                            if r is None:
                                return _Unsupported(f"step {local_s} operand {sp[1]} unresolvable")
                            op_specs_g.append(r)
                        elif sp[0] == "h":
                            g_res = tree.guards_for(sp[1])
                            if g_res is None:
                                return _Unsupported("held weight not guarded on module tree")
                            for d in g_res[0]:
                                dicts[id(d)] = d
                            elems.extend(g_res[1])
                            held_ids.append(id(sp[1]))
                            op_specs_g.append(("h", sp[1]))
                        else:
                            op_specs_g.append(sp)
                    leaf_copies = []
                    for ai, (s_src, o_src) in step_copies_l:
                        r = res_arg(ai)
                        if r is None:
                            return _Unsupported(f"mutated operand {ai} unresolvable")
                        leaf_copies.append((r, (base_step + s_src, o_src)))
                    leaf_steps.append(
                        (runner, boxed, tuple(op_specs_g), tuple(leaf_copies))
                    )
                    step_sigs.append(tuple(op_specs_g))

                def map_out(it_spec, _base_step=base_step, _res_arg=res_arg):
                    k, idx = it_spec
                    if k == 0:
                        return (0, (_base_step + idx[0], idx[1]))
                    if k == 1:
                        r = _res_arg(idx)
                        return None if r is None else (1, r)
                    if k == 2:
                        return (2, idx)
                    typ, sub = idx
                    mapped = []
                    for sub_it in sub:
                        mr = map_out(sub_it)
                        if mr is None:
                            return None
                        mapped.append(mr)
                    return (3, (typ, tuple(mapped)))

            mapped_outs = []
            for it_spec in entry.out_items:
                mr = map_out(it_spec)
                if mr is None:
                    return _Unsupported("returned backend operand is not resolvable")
                mapped_outs.append(mr)

            # Register returned tensors of this backend call so downstream backend calls can reference them.
            if entry.out_kind is None and isinstance(cap_res, torch.Tensor):
                if mapped_outs[0][0] == 0:
                    prior_call_outs[id(cap_res)] = mapped_outs[0][1]
            elif isinstance(cap_res, (tuple, list)) and len(cap_res) == len(mapped_outs):
                for t_out, mr in zip(cap_res, mapped_outs):
                    if isinstance(t_out, torch.Tensor) and mr[0] == 0:
                        prior_call_outs[id(t_out)] = mr[1]

            last_entry_out_items = tuple(mapped_outs)
            last_entry_out_kind = entry.out_kind
            last_entry_marks = tuple(entry.marks)
            last_call_res = cap_res

        assert last_entry_out_items is not None
        out_kind = last_entry_out_kind
        out_items = last_entry_out_items
        if out is not last_call_res:
            if (
                isinstance(last_call_res, (tuple, list))
                and len(last_call_res) == 1
                and out is last_call_res[0]
            ):
                out_kind = None
            elif (
                isinstance(out, (tuple, list))
                and type(out) is type(last_call_res)
                and len(out) == len(last_call_res)
                and all(a is b for a, b in zip(out, last_call_res))
            ):
                pass
            else:
                return _Unsupported("outer function reshaped backend output")

        sn = _MultiSnapshot()
        sn.leaf_steps = tuple(leaf_steps)
        sn.md_specs = tuple(md_specs)
        sn.md_aliases = tuple(md_aliases)
        sn.md_dups = tuple(md_dups)
        sn.dicts = list(dicts.values())
        sn.versions = tuple(dict_version(d) for d in sn.dicts)
        sn.elems = elems
        sn.n_unique = len({id(t) for t in flat})
        sn.out_kind = out_kind
        sn.out_items = out_items
        sn.marks = last_entry_marks
        sn.held_ids = tuple(held_ids)
        sn.step_sigs = tuple(step_sigs)
        return sn

    def identity(self) -> tuple:
        return (
            self.held_ids,
            self.md_specs,
            self.md_aliases,
            tuple(
                tuple((sp[0], sp[1]) if sp[0] != "h" else ("h", id(sp[1])) for sp in ss)
                for ss in self.step_sigs
            ),
        )

    @staticmethod
    def _rebuild_out(spec: tuple, step_outs: list, flat: list, md_vals: list) -> Any:
        typ, sub = spec
        items = []
        for kind, idx in sub:
            if kind == 0:
                items.append(step_outs[idx[0]][idx[1]])
            elif kind == 1:
                k, src = idx
                items.append(flat[src] if k == "c" else (md_vals[src] if k == "m" else src))
            elif kind == 2:
                items.append(idx)
            else:
                items.append(_MultiSnapshot._rebuild_out(idx, step_outs, flat, md_vals))
        return typ(items)

    def call(self, flat: list) -> Any:
        from torch._C._dynamo.guards import dict_version

        if tuple(map(dict_version, self.dicts)) != self.versions:
            return None
        for lst, j, t in self.elems:
            if len(lst) <= j or lst[j] is not t:
                return None
        if len({id(t) for t in flat}) != self.n_unique:
            return None
        md_vals: list[Any] = []
        if self.md_specs:
            md = _get_attn_metadata()
            if md is None:
                return None
            for spec, (exp_shape, exp_dtype, exp_stride, exp_device) in self.md_specs:
                t = _read_md_spec(md, spec)
                if (
                    not isinstance(t, torch.Tensor)
                    or tuple(t.shape) != exp_shape
                    or t.dtype != exp_dtype
                    or tuple(t.stride()) != exp_stride
                    or t.device != exp_device
                ):
                    return None
                md_vals.append(t)
            for m_i, extra_spec in self.md_aliases:
                if _read_md_spec(md, extra_spec) is not md_vals[m_i]:
                    return None
            for (ka, va), (kb, vb) in self.md_dups:
                ta = flat[va] if ka == "c" else (md_vals[va] if ka == "m" else va)
                tb = flat[vb] if kb == "c" else (md_vals[vb] if kb == "m" else vb)
                if ta is not tb:
                    return None
        step_outs: list[Any] = []
        for runner, boxed, op_specs, leaf_copies in self.leaf_steps:
            ops = [
                step_outs[sp[1]][sp[2]]
                if sp[0] == "o"
                else (
                    flat[sp[1]]
                    if sp[0] == "c"
                    else (md_vals[sp[1]] if sp[0] == "m" else sp[1])
                )
                for sp in op_specs
            ]
            outs = runner((ops,)) if boxed else runner(tuple(ops))
            step_outs.append(outs)
            for (dk, d_src), (s_src, o_src) in leaf_copies:
                dst = flat[d_src] if dk == "c" else (md_vals[d_src] if dk == "m" else d_src)
                dst.copy_(step_outs[s_src][o_src])
        items = []
        for kind, idx in self.out_items:
            if kind == 0:
                items.append(step_outs[idx[0]][idx[1]])
            elif kind == 1:
                k, src = idx
                items.append(flat[src] if k == "c" else (md_vals[src] if k == "m" else src))
            elif kind == 2:
                items.append(idx)
            else:
                items.append(_MultiSnapshot._rebuild_out(idx, step_outs, flat, md_vals))
        for pos, dims in self.marks:
            t = items[pos]
            if hasattr(t, _MARK_ATTR):
                getattr(t, _MARK_ATTR).update(dims)
            else:
                setattr(t, _MARK_ATTR, set(dims))
        if self.out_kind is tuple:
            return tuple(items)
        if self.out_kind is list:
            return items
        return items[0]


# --------------------------------------------------------------------------
# Plain `torch.compile` functions (no vLLM decorator, no AOT artifact).


class _PlainCandidate:
    __slots__ = ("entry", "guards", "n_unique")


_MAX_CANDIDATES = 8
_MAX_TRIES = 3


class DirectCall:
    """Calls a plain ``torch.compile``'d function through its recorded executables.

    A plain compiled function pays the Dynamo frame evaluation with its full
    guard check, the AOTAutograd runtime wrapper and the executable's Python
    ``__call__`` on every call. ``DirectCall`` wraps the function the call site
    calls (``fn``, e.g. a ``_static_shape_args`` wrapper around the compiled
    function). Calls are keyed by their signature (`_flatten`: every
    non-tensor value, list structure, every tensor shape, grad mode). The first
    call of a signature (normally during warmup) goes the normal way while the
    executable, its operands, the mutation epilogue and the outputs are
    recorded by identity, as `_Interceptor` does; a call that compiled is not
    recorded (the next one is). Later calls of that signature check the
    record's tensor guards (Dynamo's `TensorGuards`: dtype, device, shape,
    stride, requires_grad, dispatch keys, in C++) and alias pattern, then call
    the runner on the call's own tensors. Anything else takes the normal call.

    What it does not re-check, like any guard-free path: globals the traced
    function read (module constants), and Dynamo's global-state guards beyond
    grad mode. Use it only for functions that read neither in a way that
    changes while serving.
    """

    def __init__(
        self, fn: Any, name: str, unmark: bool = True, allow_held: bool = False
    ) -> None:
        self.fn = fn
        self.name = name
        self.unmark = unmark
        self.allow_held = allow_held
        self.entries: dict[tuple, Any] = {}
        self.tries: dict[tuple, int] = {}
        self.stats = {"direct": 0, "record": 0, "fallback": 0, "unsupported": 0}

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        try:
            sig, flat, _, _ = _flatten(args, kwargs)
            cands = self.entries.get(sig)
        except TypeError:
            self.stats["fallback"] += 1
            return self.fn(*args, **kwargs)
        if type(cands) is list:
            # TensorGuards fails on a repeated tensor: check the distinct ones.
            uniq = {id(t): t for t in flat}
            n_unique = len(uniq)
            gargs = flat if n_unique == len(flat) else list(uniq.values())
            if any(_is_unsafe_storage_view(t) for t in gargs):
                self.stats["fallback"] += 1
                return self.fn(*args, **kwargs)
            for c in cands:
                if c.n_unique == n_unique and c.guards.check(*gargs):
                    out = c.entry.call(flat)
                    if out is not None:
                        self.stats["direct"] += 1
                        return out
        elif cands is not None:
            self.stats["fallback"] += 1
            return self.fn(*args, **kwargs)
        if self.tries.get(sig, 0) >= _MAX_TRIES or (
            cands is not None and len(cands) >= _MAX_CANDIDATES
        ):
            self.stats["fallback"] += 1
            return self.fn(*args, **kwargs)
        return self._record(sig, flat, args, kwargs, cands)

    def _record(self, sig, flat, args, kwargs, cands) -> Any:
        from torch._C._dynamo.guards import TensorGuards
        from torch._dynamo.utils import counters

        self.stats["record"] += 1
        if self.unmark:
            _, flat_r, rargs, rkwargs = _flatten(args, kwargs, unmark=True)
        else:
            flat_r, rargs, rkwargs = flat, args, kwargs
        graphs = counters["stats"]["unique_graphs"]
        result, leaf_calls, copies, versions, bad = _traced_call(
            self.fn, rargs, rkwargs, tensors=flat_r
        )
        if counters["stats"]["unique_graphs"] != graphs:
            # This call compiled; record the next one.
            self.tries[sig] = self.tries.get(sig, 0) + 1
            return result
        entry = _Interceptor._build(
            flat_r, leaf_calls, copies, versions, result, bad, allow_held=self.allow_held
        )
        if type(entry) not in (_Entry, _MultiEntry):
            self.stats["unsupported"] += 1
            self.tries[sig] = _MAX_TRIES
            if cands is None:
                self.entries[sig] = entry
            logger.warning(
                "direct exec %s: call shape takes the normal call path: %s",
                self.name,
                entry.reason,
            )
            return result
        c = _PlainCandidate()
        c.entry = entry
        uniq = list({id(t): t for t in flat}.values())
        c.guards = TensorGuards(
            *uniq,
            dynamic_dims_sizes=[list(t.shape) for t in uniq],
            dynamic_dims_strides=[list(t.stride()) for t in uniq],
        )
        c.n_unique = len(uniq)
        if cands is None:
            cands = self.entries[sig] = []
        else:
            # A signature recorded before whose guards did not hold this time.
            self.tries[sig] = self.tries.get(sig, 0) + 1
        cands.append(c)
        if type(entry) is _Entry:
            logger.info(
                "direct exec %s: recorded a call shape (%d tensors, %d runner "
                "operands, %d epilogue copies, %d outputs)",
                self.name,
                len(flat),
                entry.n_in + len(entry.consts),
                len(entry.copies),
                len(entry.out_items),
            )
        else:
            logger.info(
                "direct exec %s: recorded a multi-leaf call shape (%d tensors, %d leaves, %d outputs)",
                self.name,
                len(flat),
                len(entry.steps),
                len(entry.out_items),
            )
        return result


_DIRECT_CALLS: dict[int, DirectCall] = {}
_DIRECT_EXECS: dict[int, DirectExec] = {}


def direct_call(fn: Any, name: str, *, allow_held: bool = False) -> DirectCall:
    """The process's one `DirectCall` for `fn` (records are shared by the
    warmup and the serving call sites)."""
    d = _DIRECT_CALLS.get(id(fn))
    if d is None or d.fn is not fn or d.allow_held != allow_held:
        d = _DIRECT_CALLS[id(fn)] = DirectCall(fn, name, allow_held=allow_held)
    return d


def direct_exec_telemetry() -> dict[str, dict[str, Any]]:
    """Snapshot of per-wrapper `DirectExec` and `DirectCall` counters."""
    out: dict[str, dict[str, Any]] = {}
    for d in _DIRECT_EXECS.values():
        out[f"exec:{d.name}:{id(d)}"] = {
            **d.stats,
            "fallback_reasons": dict(d.fallback_reasons),
        }
    for c in _DIRECT_CALLS.values():
        out[f"call:{c.name}:{id(c)}"] = dict(c.stats)
    return out
