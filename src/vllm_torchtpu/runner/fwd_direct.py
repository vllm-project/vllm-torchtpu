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
"""TPU_HOST_FWD_DIRECT: call the compiled backbone executable directly.

A warm decode forward runs vLLM's decorator, Dynamo's guard check, the
transformed frame's pregraph bytecode (one attribute chain per graph input),
vLLM's compiled-function wrapper, AOTAutograd's runtime wrapper and torch_tpu's
split FX forward before the executable's C++ runner sees its argument tuple,
and AOT's epilogue afterwards writes the mutated kv / index caches back. With
the same executable, the same argument tensors and the same write-backs, the
device work is the same, so this module records that tuple once per call
signature and replays it:

capture  ``FwdDirect.__call__`` runs the normal path with two recorders armed:
         the executable class's ``__call__`` (swapped in for the capture only)
         records (executable, args, results); a recorder around every
         AOTAutograd compiled_fn (installed at ``_create_runtime_wrapper``,
         one module-global check per call otherwise) records the runtime args,
         the compiled outputs and the graph's lean write-back plan
         (``aot_fast_path.lean_copy_plan``).
plan     Every executable argument and write-back destination is classified:
         a tensor found by identity among the explicit forward inputs or the
         forward context's ``attn_metadata`` tensor fields is a *source* slot
         (re-read from there every step); any other tensor is *invariant*
         (must be the same object on the next capture: params, buffers, kv
         caches, norm stacks); non-tensors are constants. Write-back sources
         and the forward's return value must be executable results by
         identity. Anything else (no / several executable calls, no lean plan,
         a varying tensor without a source) makes the key torch-only.
key      Shapes / dtypes of the forward inputs and of every tensor in the
         attention metadata, its scalar fields and sharing structure, and the
         grad / inference mode. A new key captures again.
direct   After a later capture predicts the same executable, the same argument
         objects, the same write-backs and the same return map (1 such check
         in mode 1, 9 in mode 2), the key goes direct: verify the reduced
         Dynamo guards on every call, rebuild the tuple, call the executable's
         ``_fast_runner``, run one ``torch._foreach_copy_``, and rebuild the
         return value. With ``TPU_HOST_FWD_DIRECT_RECHECK=N`` (default 32; 0
         disables rechecks), a full capture runs after N direct calls and
         doubles the interval after 4 clean rechecks up to ``max(N, 2048)``,
         turning the key off on any difference.

Limitations: an invariant tensor rebound to a new object (e.g. caches
reallocated) is only noticed at the next recheck; source-slot checks compare
shape and dtype (not stride or storage offset); and Dynamo frame side effects
outside the compiled executable are skipped while direct.
"""

from __future__ import annotations

import dataclasses
import enum
import threading
from collections.abc import Callable
from typing import Any

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ACTIVE: FwdDirect | None = None
MAX_KEYS = 32
STATS_EVERY = 2000  # periodic stats proof line (0 = off)
_MISS = object()
_GUARD_MISS = object()

# --- recorders --------------------------------------------------------------


class _Recording:
    __slots__ = ("thread", "exe_calls", "rw_calls", "aot_calls")

    def __init__(self) -> None:
        self.thread = threading.get_ident()
        self.exe_calls: list[tuple[Any, tuple, dict, Any]] = []
        self.rw_calls: list[tuple[Any, list, list]] = []
        self.aot_calls: list[tuple[Any, tuple, dict]] = []


_REC: _Recording | None = None
# executable class -> (original __call__, recording __call__)
_EXE_CLASSES: dict[type, tuple[Callable[..., Any], Callable[..., Any]]] = {}


def register_executable_class(cls: type) -> None:
    """Record calls of `cls` instances during captures (torch_tpu's
    TorchTpuCompiledExecutable; tests register a stand-in)."""
    if cls in _EXE_CLASSES:
        return
    orig = cls.__dict__.get("__call__", cls.__call__)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        out = orig(self, *args, **kwargs)
        rec = _REC
        if rec is not None and rec.thread == threading.get_ident():
            rec.exe_calls.append((self, args, kwargs, out))
        return out

    _EXE_CLASSES[cls] = (orig, __call__)


def register_aot_class(cls: type) -> None:
    """Record calls of Dynamo's AOTCompiledFunction (vLLM's aot_compiled_fn)
    during captures: the guard set and the frame arguments it is checked on."""
    if cls in _EXE_CLASSES:
        return
    orig = cls.__dict__.get("__call__", cls.__call__)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        rec = _REC
        if rec is not None and rec.thread == threading.get_ident():
            rec.aot_calls.append((self, args, kwargs))
        return orig(self, *args, **kwargs)

    _EXE_CLASSES[cls] = (orig, __call__)


def _original_call(exe: Any) -> Callable[..., Any] | None:
    for cls in type(exe).__mro__:
        if cls in _EXE_CLASSES:
            return _EXE_CLASSES[cls][0]
    return None


def _wrap_compiled_fn(
    compiled_fn: Callable[..., Any], info: tuple
) -> Callable[..., Any]:
    try:
        boxed = bool(compiled_fn._boxed_call)  # type: ignore[attr-defined]
    except AttributeError:
        boxed = False

    def recorded(args: list[Any]) -> Any:
        rec = _REC
        if rec is None or rec.thread != threading.get_ident():
            return compiled_fn(args) if boxed else compiled_fn(*args)
        saved = list(args)
        outs = compiled_fn(args) if boxed else compiled_fn(*args)
        rec.rw_calls.append(
            (info, saved, list(outs) if isinstance(outs, (list, tuple)) else [outs])
        )
        return outs

    recorded._boxed_call = True  # type: ignore[attr-defined]
    return recorded


def install_runtime_wrapper_recorder() -> None:
    import torch._functorch.aot_autograd  # noqa: F401  (import order)
    from torch._functorch._aot_autograd import runtime_wrappers as rw
    from torch_tpu._internal.compile.split_compiler import _SplitCompiledExecutable

    from vllm_torchtpu.runner.aot_fast_path import lean_copy_plan

    prev = rw._create_runtime_wrapper
    if prev.__dict__.get("_tpu_fwd_direct", False):
        return

    def _create_runtime_wrapper(compiled_fn, *, runtime_metadata, **kwargs):
        plan = lean_copy_plan(
            runtime_metadata, kwargs["trace_joint"], kwargs["keep_input_mutations"]
        )
        # A torch_tpu split executable with a recompile_fn handshakes with
        # the other ranks on every call (DISPATCH_STAGE): never direct.
        handshake = (
            isinstance(compiled_fn, _SplitCompiledExecutable)
            and compiled_fn.recompile_fn is not None
        )
        info = (None if handshake else plan, bool(kwargs.get("disable_amp", False)))
        return prev(
            _wrap_compiled_fn(compiled_fn, info),
            runtime_metadata=runtime_metadata,
            **kwargs,
        )

    _create_runtime_wrapper.__dict__["_tpu_fwd_direct"] = True
    _create_runtime_wrapper.__dict__["_tpu_original"] = prev
    # install_lean_epilogue's idempotency check reads this attribute.
    _create_runtime_wrapper.__dict__["_tpu_lean_epilogue"] = prev.__dict__.get(
        "_tpu_lean_epilogue", False
    )
    rw._create_runtime_wrapper = _create_runtime_wrapper


# --- key and sources --------------------------------------------------------

_SCALARS = (int, float, str, bool, enum.Enum)
_DEPTH = 6
_FIELDS: dict[type, tuple[str, ...]] = {}


def _field_names(obj: Any) -> tuple[str, ...]:
    t = type(obj)
    names = _FIELDS.get(t)
    if names is None:
        names = _FIELDS[t] = tuple(f.name for f in dataclasses.fields(obj))
    return names


def _desc(obj: Any, depth: int, memo: dict[int, int]) -> Any:
    if obj is None or isinstance(obj, _SCALARS):
        return obj
    if isinstance(obj, torch.Tensor):
        return (obj.shape, obj.dtype)
    i = memo.get(id(obj))
    if i is not None:
        return ("@", i)
    memo[id(obj)] = len(memo)
    if depth <= 0:
        return type(obj)
    if isinstance(obj, dict):
        return tuple((k, _desc(v, depth - 1, memo)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return (type(obj), tuple(_desc(v, depth - 1, memo) for v in obj))
    if dataclasses.is_dataclass(obj):
        out: list[Any] = [type(obj)]
        for n in _field_names(obj):
            v: Any = getattr(obj, n, None)
            if isinstance(v, torch.Tensor):
                out.append((v.shape, v.dtype))
            elif v is None or type(v) in (int, str, bool, float):
                out.append(v)
            else:
                out.append(_desc(v, depth - 1, memo))
        return tuple(out)
    return type(obj)


def _desc_md(md: Any) -> Any:
    """`_desc(md)` with a fast path for vLLM's per-layer dict, whose layers
    share one metadata object per kv-cache group: keys, the sharing pattern and
    one description per distinct object."""
    if type(md) is not dict:
        return _desc(md, _DEPTH, {})
    # Identity loops, no per-layer id(): the dict has one entry per layer.
    vals = list(md.values())
    first = vals[0] if vals else None
    distinct = [first]
    pattern: Any = len(vals)
    for v in vals:
        if v is not first:
            distinct, pat = [], []
            for w in vals:
                k = 0
                for d in distinct:
                    if d is w:
                        break
                    k += 1
                else:
                    distinct.append(w)
                pat.append(k)
            pattern = tuple(pat)
            break
    memo: dict[int, int] = {}
    return (
        tuple(md),
        pattern,
        tuple([_desc(o, _DEPTH - 1, memo) for o in distinct]),
    )


def fingerprint(kwargs: dict[str, Any], md: Any) -> tuple:
    """The direct-path key of one forward call."""
    kw = tuple(
        (k, (v.shape, v.dtype) if isinstance(v, torch.Tensor) else _desc(v, 1, {}))
        for k, v in kwargs.items()
    )
    return (
        kw,
        _desc_md(md),
        torch.is_grad_enabled(),
        torch.is_inference_mode_enabled(),
    )


def _walk(
    obj: Any, steps: tuple, out: dict[int, tuple], depth: int, seen: set[int]
) -> None:
    if isinstance(obj, torch.Tensor):
        out.setdefault(id(obj), steps)
        return
    if obj is None or isinstance(obj, _SCALARS) or depth <= 0 or id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, dict):
        for k, v in obj.items():
            _walk(v, steps + ((0, k),), out, depth - 1, seen)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _walk(v, steps + ((0, i),), out, depth - 1, seen)
    elif dataclasses.is_dataclass(obj):
        for n in _field_names(obj):
            _walk(getattr(obj, n, None), steps + ((1, n),), out, depth - 1, seen)
    elif not isinstance(obj, (torch.nn.Module, type)):
        # plain metadata objects (not dataclasses): their instance attributes
        try:
            obj_vars = vars(obj)
        except TypeError:
            obj_vars = None
        if isinstance(obj_vars, dict):
            for n, v in list(obj_vars.items()):
                if not n.startswith("__"):
                    _walk(v, steps + ((1, n),), out, depth - 1, seen)


def _sources(kwargs: dict[str, Any], md: Any) -> dict[int, tuple]:
    """id(tensor) -> (root, steps); root 0 = forward kwargs, 1 = attn_metadata,
    2 = the rest of the forward context, 3.. = _global_roots()."""
    out: dict[int, tuple] = {}
    for k, v in kwargs.items():
        if isinstance(v, torch.Tensor):
            out.setdefault(id(v), (0, ((0, k),)))
    found: dict[int, tuple] = {}
    _walk(md, (), found, _DEPTH, set())
    for i, steps in found.items():
        out.setdefault(i, (1, steps))
    # root 2: the rest of vLLM's forward context (e.g. KV connector / offload
    # step metadata read by the model).
    fc = _forward_context()
    if fc is not None:
        found = {}
        _walk(fc, (), found, _DEPTH, {id(md)} if md is not None else set())
        for i, steps in found.items():
            out.setdefault(i, (2, steps))
    # roots 3..: module globals the forward reads per step (Dynamo lifts them
    # to graph inputs), e.g. the token padding mask TPU_HOST_TOKEN_PADDING_REUSE
    # swaps to another cached device tensor every step.
    for r, root in enumerate(_global_roots()):
        found = {}
        _walk(root, (), found, _DEPTH, set())
        for i, steps in found.items():
            out.setdefault(i, (3 + r, steps))
    return out


def _global_roots() -> list[Any]:
    from vllm_torchtpu.layers.adapter import token_padding

    return [token_padding._padding_state]


def _forward_context() -> Any:
    from vllm.forward_context import (
        get_forward_context,
        is_forward_context_available,
    )

    return get_forward_context() if is_forward_context_available() else None


def _arg_desc(x: Any) -> str:
    if isinstance(x, torch.Tensor):
        return f"tensor{tuple(x.shape)} {x.dtype} id {id(x) & 0xFFFFFF:06x}"
    return f"{type(x).__name__} {str(x)[:40]}"


def _resolve(kwargs: dict[str, Any], md: Any, src: tuple) -> Any:
    root, steps = src
    obj = (
        kwargs
        if root == 0
        else md
        if root == 1
        else _forward_context()
        if root == 2
        else _global_roots()[root - 3]
    )
    try:
        for kind, k in steps:
            obj = obj[k] if kind == 0 else getattr(obj, k)
    except (KeyError, IndexError, AttributeError, TypeError):
        return None
    return obj


# --- plan -------------------------------------------------------------------


class _Ineligible(Exception):
    pass


def _classify(obj: Any, srcs: dict[int, tuple]) -> tuple:
    """(1, source) for a source tensor, else (0, obj): invariant or constant."""
    if isinstance(obj, torch.Tensor):
        s = srcs.get(id(obj))
        if s is not None:
            return (1, s)
    return (0, obj)


def _ret_map(out: Any, res_idx: dict[int, int]) -> tuple:
    if out is None:
        return ("n",)
    if isinstance(out, torch.Tensor):
        i = res_idx.get(id(out))
        if i is None:
            raise _Ineligible(
                "the forward returns a tensor that is not an executable result"
            )
        return ("t", i)
    if type(out) in (list, tuple):
        return ("s", type(out), tuple(_ret_map(o, res_idx) for o in out))
    raise _Ineligible(f"the forward returns {type(out).__name__}")


def _build_ret(m: tuple, res: Any) -> Any:
    if m[0] == "t":
        return res[m[1]]
    if m[0] == "n":
        return None
    items = [_build_ret(c, res) for c in m[2]]
    return items if m[1] is list else tuple(items)


# --- Dynamo guards -------------------------------------------------------------

# Leaf guards on tensors (shape / stride / dtype / device / aliasing: the key and
# the source-slot checks cover the varying tensors, identity the invariant ones)
# and TYPE_MATCH (kept on the path to any kept guard, dropped on dead ends).
_DROPPED_GUARDS = frozenset(
    {
        "TENSOR_MATCH",
        "DIMENSION_DYNAMIC_MARKING_GUARD",
        "NO_TENSOR_ALIASING",
        "TENSOR_ALIASING",
        "TYPE_MATCH",
    }
)
_REDUCED: dict[int, tuple[Any, Any, int, int]] = {}


def reduce_guards(gmw: Any) -> tuple[Any, int, int]:
    """(root, kept leaf guards, all leaf guards): a clone of a Dynamo guard
    manager with every node that holds a guard on Python state (EQUALS_MATCH,
    ID_MATCH, DICT_CONTAINS, LENGTH_CHECK, global state, ...) and the nodes on
    the path to it; tensor-only nodes are left out."""
    hit = _REDUCED.get(id(gmw))
    if hit is not None and hit[0] is gmw:
        return hit[1], hit[2], hit[3]
    from torch._C._dynamo.guards import DictGuardManager

    chosen: set[str] = set()
    counts = [0, 0]

    def kids(n: Any) -> list[Any]:
        if isinstance(n, DictGuardManager):
            out = []
            for _, (k, v) in sorted(n.get_key_value_managers().items()):
                out += [c for c in (k, v) if c is not None]
            return out
        return list(n.get_child_managers())

    def visit(n: Any) -> tuple[bool, int]:
        leaves = n.get_leaf_guards()
        own = sum(1 for g in leaves if type(g).__name__ not in _DROPPED_GUARDS)
        keep, below = own > 0, 0
        for c in kids(n):
            k, b = visit(c)
            keep |= k
            below += b
        counts[1] += len(leaves)
        if keep:
            chosen.add(n.get_source())
            return True, below + len(leaves)
        return False, below

    root = gmw.root
    _, _ = visit(root)
    chosen.add(root.get_source())
    reduced = gmw.clone_with_chosen_sources(chosen)

    def count(n: Any) -> int:
        return len(n.get_leaf_guards()) + sum(count(c) for c in kids(n))

    counts[0] = count(reduced)
    _REDUCED[id(gmw)] = (gmw, reduced, counts[0], counts[1])
    return reduced, counts[0], counts[1]


@dataclasses.dataclass
class _Guards:
    owner: Any  # the AOTCompiledFunction whose guards are checked
    root: Any  # reduce_guards()
    kept: int
    total: int
    args: list[tuple]  # frame argument slots (_classify)
    kwargs: dict[str, tuple]
    make_locals: Callable[[list, dict], dict]

    def frame_args(self, kwargs: dict[str, Any], md: Any) -> tuple[list, dict]:
        a = [_resolve(kwargs, md, v) if k == 1 else v for k, v in self.args]
        kw = {
            n: (_resolve(kwargs, md, v) if k == 1 else v)
            for n, (k, v) in self.kwargs.items()
        }
        return a, kw

    def check(self, kwargs: dict[str, Any], md: Any) -> bool:
        a, kw = self.frame_args(kwargs, md)
        return bool(self.root.check(self.make_locals(a, kw)))


def _guard_plan(rec: _Recording, srcs: dict[int, tuple]) -> _Guards:
    """The guard set of the vLLM ``aot_compiled_fn`` frame that ran."""
    if len(rec.aot_calls) != 1:
        raise _Ineligible(f"{len(rec.aot_calls)} aot_compiled_fn calls in the forward")
    fn, a, kw = rec.aot_calls[0]
    gmw = fn._artifacts.guard_manager
    owner = fn

    def make_locals(a: list, kw: dict, _fn: Any = fn) -> dict:
        return _fn.prepare_f_locals(*a, **kw)

    if gmw is None:
        raise _Ineligible("the forward's guard manager is not loaded")
    try:
        root, kept, total = reduce_guards(gmw)
    except (AttributeError, RuntimeError, TypeError) as ex:
        logger.warning(
            "TPU_HOST_FWD_DIRECT: guard set not readable (%s: %s); keeping torch path.",
            type(ex).__name__,
            ex,
        )
        raise _Ineligible(f"guard set not readable ({type(ex).__name__})") from ex
    g = _Guards(
        owner,
        root,
        kept,
        total,
        [_classify(x, srcs) for x in a],
        {n: _classify(v, srcs) for n, v in kw.items()},
        make_locals,
    )
    if not root.check(make_locals(list(a), dict(kw))):
        raise _Ineligible("the reduced guard set fails on the capture's own frame")
    return g


def _same(a: Any, b: Any) -> bool:
    """Tensors (and the module) by identity, other constants by value."""
    if a is b:
        return True
    if isinstance(a, (torch.Tensor, torch.nn.Module)) or isinstance(
        b, (torch.Tensor, torch.nn.Module)
    ):
        return False
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - e.g. an array constant
        return False


@dataclasses.dataclass
class _Plan:
    exe: Any
    runner: Callable[[Any], Any]
    boxed: bool
    args: list[tuple]  # executable argument slots
    dsts: list[tuple]  # write-back destination slots
    src_idx: list[int]  # write-back source = executable result index
    ret: tuple
    disable_amp: bool
    shapes: list[tuple]  # (shape, dtype) per source slot of args, in order
    guards: _Guards

    @property
    def n_varying(self) -> int:
        return sum(1 for k, _ in self.args if k == 1)

    def resolve(self, kwargs: dict[str, Any], md: Any, slots: list[tuple]) -> list[Any]:
        return [_resolve(kwargs, md, v) if k == 1 else v for k, v in slots]

    def predicts(self, other: _Plan, kwargs: dict[str, Any], md: Any) -> str | None:
        """None when `other` (this step's capture) is what this plan replays."""
        if other.exe is not self.exe or other.boxed != self.boxed:
            return "another executable"
        if other.disable_amp != self.disable_amp or other.ret != self.ret:
            return "another return map"
        if other.src_idx != self.src_idx or len(other.dsts) != len(self.dsts):
            return "other write-backs"
        if len(other.args) != len(self.args):
            return "another argument count"
        if other.guards.owner is not self.guards.owner:
            return "another Dynamo guard set"
        for mine, theirs in zip(
            self.guards.frame_args(kwargs, md), other.guards.frame_args(kwargs, md)
        ):
            pairs = (
                zip(mine, theirs)
                if isinstance(mine, list)
                else ((mine.get(n, _MISS), theirs[n]) for n in theirs)
            )
            if len(mine) != len(theirs) or not all(_same(a, b) for a, b in pairs):
                return "other guarded frame arguments"
        for what, mine, theirs in (
            ("argument", self.args, other.args),
            ("write-back destination", self.dsts, other.dsts),
        ):
            want = self.resolve(kwargs, md, mine)
            got = other.resolve(kwargs, md, theirs)
            for i, (a, b) in enumerate(zip(want, got)):
                if not _same(a, b):
                    return (
                        f"{what} {i} is another object or value "
                        f"({_arg_desc(a)} vs {_arg_desc(b)}, slot {mine[i][0]})"
                    )
        return None


def build_plan(rec: _Recording, kwargs: dict[str, Any], md: Any, out: Any) -> _Plan:
    if len(rec.exe_calls) != 1:
        raise _Ineligible(f"{len(rec.exe_calls)} executable calls in the forward")
    if len(rec.rw_calls) != 1:
        raise _Ineligible(f"{len(rec.rw_calls)} AOTAutograd graphs in the forward")
    exe, call_args, call_kwargs, res = rec.exe_calls[0]
    if call_kwargs:
        raise _Ineligible("executable called with keyword arguments")
    (lean, disable_amp), rw_args, rw_outs = rec.rw_calls[0]
    if lean is None:
        raise _Ineligible(
            "the graph's epilogue is not plain input copies, or its executable "
            "handshakes per call"
        )
    boxed = len(call_args) == 1 and isinstance(call_args[0], (list, tuple))
    flat = list(call_args[0]) if boxed else list(call_args)
    if not isinstance(res, (list, tuple)):
        raise _Ineligible(f"executable returned {type(res).__name__}")
    res_idx: dict[int, int] = {}
    for i, r in enumerate(res):
        if isinstance(r, torch.Tensor):
            res_idx.setdefault(id(r), i)
    srcs = _sources(kwargs, md)
    args = [_classify(a, srcs) for a in flat]
    dsts, src_idx = [], []
    for slot, inp in lean[1]:
        s = rw_outs[slot]
        i = res_idx.get(id(s)) if isinstance(s, torch.Tensor) else None
        if i is None:
            raise _Ineligible(
                f"mutated input {inp}'s new value is not an executable result"
            )
        dsts.append(_classify(rw_args[inp], srcs))
        src_idx.append(i)
    ret = _ret_map(out, res_idx)
    fast = exe._fast_runner
    if fast is not None:
        runner = fast
    else:
        orig = _original_call(exe)
        if orig is None:
            raise _Ineligible(f"unregistered executable class {type(exe).__name__}")
        runner = lambda a, _o=orig, _e=exe: _o(_e, *a)  # noqa: E731
    shapes = [(a.shape, a.dtype) for (k, _), a in zip(args, flat) if k == 1]
    guards = _guard_plan(rec, srcs)
    return _Plan(
        exe, runner, boxed, args, dsts, src_idx, ret, disable_amp, shapes, guards
    )


class _Compiled:
    """The per-step replay of a plan, flattened for the hot path."""

    __slots__ = (
        "base",
        "var",
        "dbase",
        "dvar",
        "src_idx",
        "runner",
        "boxed",
        "ret",
        "amp",
        "ret_i",
        "guards",
    )

    def __init__(self, p: _Plan):
        self.base = [None if k == 1 else v for k, v in p.args]
        shp = iter(p.shapes)
        self.var = [
            (i, v[0], v[1], *next(shp)) for i, (k, v) in enumerate(p.args) if k == 1
        ]
        self.dbase = [None if k == 1 else v for k, v in p.dsts]
        self.dvar = [(i, v[0], v[1]) for i, (k, v) in enumerate(p.dsts) if k == 1]
        self.src_idx = p.src_idx
        self.runner = p.runner
        self.boxed = p.boxed
        self.ret = p.ret
        self.ret_i = p.ret[1] if p.ret[0] == "t" else None
        self.amp = p.disable_amp
        self.guards = p.guards

    def run(self, kwargs: dict[str, Any], md: Any) -> Any:
        if not self.guards.check(kwargs, md):
            return _GUARD_MISS
        args = self.base[:]
        for i, root, steps, shape, dtype in self.var:
            t = _resolve(kwargs, md, (root, steps))
            if type(t) is not torch.Tensor and not isinstance(t, torch.Tensor):
                return _MISS
            if t.shape != shape or t.dtype != dtype:
                return _MISS
            args[i] = t
        dsts = self.dbase
        if self.dvar:
            dsts = dsts[:]
            for i, root, steps in self.dvar:
                t = _resolve(kwargs, md, (root, steps))
                if not isinstance(t, torch.Tensor):
                    return _MISS
                dsts[i] = t
        call = (args,) if self.boxed else tuple(args)
        if self.amp:
            with torch._C._DisableAutocast():
                res = self.runner(call)
        else:
            res = self.runner(call)
        if dsts:
            srcs = [res[i] for i in self.src_idx]
            torch._foreach_copy_(dsts, srcs)
        if self.ret_i is not None:
            return res[self.ret_i]
        return _build_ret(self.ret, res)


# --- the switch ---------------------------------------------------------------

_CAPTURE, _DIRECT, _TORCH = 0, 1, 2
_RECHECK_BACKOFF_AFTER = 4
_RECHECK_BACKOFF_CAP = 2048


class _Entry:
    __slots__ = (
        "state",
        "plan",
        "compiled",
        "clean",
        "calls",
        "proved",
        "rechecks",
        "next_recheck",
    )

    def __init__(self) -> None:
        self.state = _CAPTURE
        self.plan: _Plan | None = None
        self.compiled: _Compiled | None = None
        self.clean = 0
        self.calls = 0
        self.proved = False
        self.rechecks = 0
        self.next_recheck = 0


def _default_attn_metadata() -> Any:
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if not is_forward_context_available():
        return None
    return get_forward_context().attn_metadata


def _short_key(key: tuple) -> str:
    kw = ",".join(
        f"{k}={tuple(d[0])}"
        if isinstance(d, tuple) and len(d) == 2 and isinstance(d[0], torch.Size)
        else f"{k}={d}"
        for k, d in key[0]
    )
    return f"[{kw}; md#{hash(key[1]) & 0xFFFFFFFF:08x}]"


class FwdDirect:
    """Call `model(**kwargs)` or replay its executable (see module doc)."""

    def __init__(
        self,
        mode: int = 1,
        recheck: int = 32,
        attn_metadata_fn: Callable[[], Any] | None = None,
    ) -> None:
        self.mode = int(mode)
        self.need = 1 if self.mode == 1 else 9  # predicted captures before direct
        self.recheck = int(recheck)
        self.md_fn = attn_metadata_fn or _default_attn_metadata
        self.entries: dict[tuple, _Entry] = {}
        self.stats = {
            "direct": 0,
            "capture": 0,
            "torch": 0,
            "miss": 0,
            "guard_miss": 0,
            "off": 0,
        }
        self._proofs = 0
        self._n = 0

    def __call__(self, model: Callable[..., Any], **kwargs: Any) -> Any:
        self._n += 1
        if STATS_EVERY and self._n % STATS_EVERY == 0:
            self.log_stats()
        md = self.md_fn()
        try:
            key = fingerprint(kwargs, md)
            e = self.entries.get(key)
        except TypeError:  # unhashable field
            self.stats["torch"] += 1
            return model(**kwargs)
        if e is None:
            if len(self.entries) >= MAX_KEYS:
                self.stats["torch"] += 1
                return model(**kwargs)
            e = self.entries[key] = _Entry()
        if e.state == _DIRECT and e.compiled is not None:
            e.calls += 1
            if not (self.recheck and e.calls == e.next_recheck):
                out = e.compiled.run(kwargs, md)
                if out is _GUARD_MISS:
                    # Python state Dynamo guards on changed: the normal path
                    # (which raises for an aot_compiled_fn whose guards fail).
                    self.stats["guard_miss"] += 1
                    return model(**kwargs)
                if out is not _MISS:
                    self.stats["direct"] += 1
                    if not e.proved:
                        e.proved = True
                        self._proof(key, e, md)
                    return out
                self.stats["miss"] += 1
                return model(**kwargs)
        elif e.state == _TORCH:
            self.stats["torch"] += 1
            return model(**kwargs)
        return self._capture(key, e, model, kwargs, md)

    def _capture(
        self, key: tuple, e: _Entry, model, kwargs: dict[str, Any], md: Any
    ) -> Any:
        global _REC
        self.stats["capture"] += 1
        rec = _Recording()
        swapped = []
        for cls, (_, recording) in _EXE_CLASSES.items():
            swapped.append((cls, cls.__dict__.get("__call__")))
            cls.__call__ = recording
        _REC = rec
        try:
            out = model(**kwargs)
        finally:
            _REC = None
            for cls, saved in swapped:
                if saved is None:
                    del cls.__call__
                else:
                    cls.__call__ = saved
        try:
            plan = build_plan(rec, kwargs, md, out)
        except _Ineligible as ex:
            self._off(key, e, str(ex))
            return out
        if e.plan is None:
            e.plan = plan
            return out
        why = e.plan.predicts(plan, kwargs, md)
        if why is not None:
            self._off(key, e, why)
            return out
        e.clean += 1
        if e.state == _CAPTURE and e.clean >= self.need:
            e.compiled = _Compiled(e.plan)
            e.state = _DIRECT
            e.calls = 0
            e.rechecks = 0
            e.next_recheck = self.recheck
        elif e.state == _DIRECT and self.recheck:
            e.rechecks += 1
            if e.rechecks < _RECHECK_BACKOFF_AFTER:
                step = self.recheck
            else:
                shift = min(e.rechecks - _RECHECK_BACKOFF_AFTER + 1, 16)
                step = min(
                    self.recheck << shift,
                    max(self.recheck, _RECHECK_BACKOFF_CAP),
                )
            e.next_recheck = e.calls + step
        return out

    def log_stats(self) -> None:
        """Periodic proof line: direct hit rate and fallback counts since start."""
        st = self.stats
        logger.info(
            "TPU_HOST_FWD_DIRECT stats after %d forwards: direct %d (%.1f%%) "
            "capture %d torch %d miss %d guard_miss %d off %d keys %d "
            "direct_keys %d.",
            self._n,
            st["direct"],
            100.0 * st["direct"] / max(self._n, 1),
            st["capture"],
            st["torch"],
            st["miss"],
            st["guard_miss"],
            st["off"],
            len(self.entries),
            sum(1 for e in self.entries.values() if e.state == _DIRECT),
        )

    def _off(self, key: tuple, e: _Entry, why: str) -> None:
        was_direct = e.state == _DIRECT
        e.state, e.compiled = _TORCH, None
        self.stats["off"] += 1
        (logger.warning if was_direct else logger.info)(
            "TPU_HOST_FWD_DIRECT: key %s stays on the torch path%s: %s.",
            _short_key(key),
            " (recheck after direct calls)" if was_direct else "",
            why,
        )

    def _proof(self, key: tuple, e: _Entry, md: Any) -> None:
        self._proofs += 1
        p = e.plan
        if p is None:
            return
        logger.info(
            "TPU_HOST_FWD_DIRECT=%d: first direct call #%d key=%s n_args=%d "
            "n_varying=%d n_mutated=%d md_objs=%s guards=%d/%d (initial recheck %d).",
            self.mode,
            self._proofs,
            _short_key(key),
            len(p.args),
            p.n_varying,
            len(p.dsts),
            len(_desc_md(md)[2]) if type(md) is dict else type(md).__name__,
            p.guards.kept,
            p.guards.total,
            self.recheck,
        )


def install_fwd_direct(mode: int | None = None, recheck: int | None = None) -> None:
    """Patch-registry entry: arm the recorders and the runner's switch."""
    global ACTIVE
    from vllm_torchtpu import envs

    if mode is None:
        mode = int(envs.TPU_HOST_FWD_DIRECT)
    if mode <= 0 or ACTIVE is not None:
        return
    if recheck is None:
        recheck = int(envs.TPU_HOST_FWD_DIRECT_RECHECK)
    from vllm_torchtpu.runner.aot_fast_path import install_lean_epilogue

    install_lean_epilogue()  # env-driven no-op unless on; must wrap before the recorder
    install_runtime_wrapper_recorder()
    from torch_tpu._internal.compile.torch_tpu_compiled_executable import (
        TorchTpuCompiledExecutable,
    )

    register_executable_class(TorchTpuCompiledExecutable)
    from torch._dynamo.aot_compile import AOTCompiledFunction

    register_aot_class(AOTCompiledFunction)
    ACTIVE = FwdDirect(mode, recheck)
    logger.warning(
        "TPU_HOST_FWD_DIRECT=%d on: warm backbone forwards call the compiled "
        "executable directly (%s, initial recheck %d, backoff cap %d).",
        mode,
        "1 predicted capture" if mode == 1 else "9 predicted captures",
        recheck,
        max(recheck, _RECHECK_BACKOFF_CAP) if recheck else 0,
    )
