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
"""A lean copy of the Dynamo-transformed forward of an AOT-compiled model.

vLLM's ``support_torch_compile`` calls the model through
``AOTCompiledFunction.fn``: the forward's bytecode as Dynamo rewrote it. Before
the compiled graph it loads every graph input from its source, and every
parameter, buffer and cache of the model is one, reached from ``self`` through
the ``_modules`` dict of each module on the way: about ten instructions per
input, ten thousand per step for an 882-input graph.

That code is straight-line. :func:`lean_function` reads it symbolically and
writes it again as Python with the module tree resolved once: an input
``self._modules['layers']._modules['0']._parameters['weight']`` becomes a
lookup of ``'weight'`` in that module's ``_parameters`` dict, so every value
is still read when the function runs, as in the original. The calls, stores
and the return keep their order, and a value is read before any call or
store the original read it before. A module tree that changes after the
function is built is not seen; vLLM builds the model before it compiles it
and does not swap modules afterwards. Code with an instruction outside the
set Dynamo emits for such a function is refused (:class:`Unsupported`).
"""

from __future__ import annotations

import dataclasses
import dis
import inspect
import math
import types
from collections.abc import Callable
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Module attributes that stay the same object for a module's lifetime.
_FIXED_DICTS = ("_parameters", "_buffers")
# Calls Dynamo puts in a transformed forward that change no Python object
# the forward reads. A load still pending across any other call (the graph
# call included) or a store is read into a variable before it.
_CALLS_THAT_CHANGE_NOTHING = frozenset(
    (
        "call_size",
        "device",
        "get_current_stream",
        "record_pregraph_bytecode_enter",
        "record_pregraph_bytecode_exit",
        "store_user_object_weakrefs",
    )
)
_LITERALS = (str, int, float, bool, type(None))


class Unsupported(Exception):
    """The code holds something :func:`lean_function` does not rewrite."""


class _Null:
    """The NULL that PUSH_NULL and LOAD_GLOBAL/LOAD_ATTR push for CALL."""


_NULL = _Null()


@dataclasses.dataclass(frozen=True)
class Const:
    value: Any


@dataclasses.dataclass(frozen=True)
class Arg:
    name: str


@dataclasses.dataclass(frozen=True)
class Glob:
    name: str


@dataclasses.dataclass(frozen=True)
class Attr:
    base: Any
    name: str


@dataclasses.dataclass(frozen=True)
class Item:
    base: Any
    key: Any


@dataclasses.dataclass(frozen=True)
class Slice:
    start: Any
    stop: Any


@dataclasses.dataclass(frozen=True)
class Tuple:
    items: tuple


@dataclasses.dataclass(frozen=True)
class Var:
    """The value an earlier statement assigned."""

    index: int


@dataclasses.dataclass(frozen=True)
class Call:
    func: Any
    args: tuple


@dataclasses.dataclass(frozen=True)
class BuildList:
    items: tuple


# Statements: ("assign", Var, expr), ("expr", expr), ("setitem", container,
# key, value), ("return", expr).


@dataclasses.dataclass
class Program:
    """A straight-line function read symbolically."""

    arg_names: tuple[str, ...]
    statements: list[tuple]


def read(code: types.CodeType) -> Program:
    """Interpret ``code`` symbolically. Raises :class:`Unsupported` for any
    instruction outside the straight-line subset."""
    if code.co_freevars or code.co_cellvars:
        raise Unsupported("closure variables")
    if code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS):
        raise Unsupported("*args or **kwargs")
    if code.co_kwonlyargcount:
        raise Unsupported("keyword-only arguments")
    arg_names = code.co_varnames[: code.co_argcount]
    local: dict[str, Any] = {name: Arg(name) for name in arg_names}
    stack: list[Any] = []
    statements: list[tuple] = []

    def assign(expr: Any) -> Var:
        var = Var(len(statements))
        statements.append(("assign", var, expr))
        return var

    def read_pending_loads(*operands: Any) -> list[Any]:
        """Read the loads still pending on the stack and in locals into
        variables, and return ``operands`` with those reads in place."""
        read: dict[int, Var] = {}

        def now(expr: Any) -> Any:
            if not _has_load(expr):
                return expr
            if id(expr) not in read:
                read[id(expr)] = assign(expr)
            return read[id(expr)]

        stack[:] = [now(e) for e in stack]
        for name, expr in list(local.items()):
            local[name] = now(expr)
        return [read.get(id(e), e) for e in operands]

    def pop(n: int) -> list[Any]:
        if n == 0:
            return []
        if len(stack) < n:
            raise Unsupported("stack underflow")
        items = stack[-n:]
        del stack[-n:]
        return items

    for ins in dis.get_instructions(code):
        op = ins.opname
        if op in ("RESUME", "NOP", "EXTENDED_ARG", "CACHE"):
            continue
        if op == "LOAD_FAST":
            if ins.argval not in local:
                raise Unsupported(f"unbound local {ins.argval}")
            stack.append(local[ins.argval])
        elif op == "STORE_FAST":
            local[ins.argval] = pop(1)[0]
        elif op == "DELETE_FAST":
            local.pop(ins.argval, None)
        elif op == "LOAD_CONST":
            stack.append(Const(ins.argval))
        elif op == "LOAD_GLOBAL":
            if ins.arg & 1:
                stack.append(_NULL)
            stack.append(Glob(ins.argval))
        elif op == "LOAD_ATTR":
            (base,) = pop(1)
            if ins.arg & 1:
                stack.append(_NULL)
            stack.append(Attr(base, ins.argval))
        elif op == "PUSH_NULL":
            stack.append(_NULL)
        elif op == "COPY":
            stack.append(stack[-ins.arg])
        elif op == "SWAP":
            stack[-1], stack[-ins.arg] = stack[-ins.arg], stack[-1]
        elif op == "POP_TOP":
            pop(1)
        elif op == "BINARY_SUBSCR":
            base, key = pop(2)
            stack.append(Item(base, key))
        elif op == "STORE_SUBSCR":
            value, container, key = read_pending_loads(*pop(3))
            statements.append(("setitem", container, key, value))
        elif op == "BINARY_SLICE":
            base, start, stop = pop(3)
            stack.append(Item(base, Slice(start, stop)))
        elif op == "STORE_SLICE":
            value, container, start, stop = read_pending_loads(*pop(4))
            statements.append(("setitem", container, Slice(start, stop), value))
        elif op == "BUILD_SLICE":
            if ins.arg != 2:
                raise Unsupported("slice with a step")
            start, stop = pop(2)
            stack.append(Slice(start, stop))
        elif op == "BUILD_TUPLE":
            stack.append(Tuple(tuple(pop(ins.arg))))
        elif op == "BUILD_LIST":
            # A list is a new object each run: assign it once so every use
            # sees that one list.
            stack.append(assign(BuildList(tuple(pop(ins.arg)))))
        elif op == "LIST_EXTEND":
            (seq,) = read_pending_loads(*pop(1))
            target = stack[-ins.arg]
            statements.append(("expr", Call(Attr(target, "extend"), (seq,))))
        elif op == "CALL":
            args = pop(ins.arg)
            first, second = pop(2)
            if first is _NULL:
                func, args = second, args
            else:
                func, args = first, [second, *args]
            if func is _NULL or any(a is _NULL for a in args):
                raise Unsupported("malformed call")
            if not _changes_nothing(func):
                func, *args = read_pending_loads(func, *args)
            stack.append(assign(Call(func, tuple(args))))
        elif op == "RETURN_VALUE":
            statements.append(("return", pop(1)[0]))
            break
        elif op == "RETURN_CONST":
            statements.append(("return", Const(ins.argval)))
            break
        else:
            raise Unsupported(f"instruction {op}")
    else:
        raise Unsupported("no return")
    return Program(arg_names=arg_names, statements=statements)


def _has_load(expr: Any) -> bool:
    if isinstance(expr, (Attr, Item)):
        return True
    if isinstance(expr, (Tuple, BuildList)):
        return any(map(_has_load, expr.items))
    if isinstance(expr, Slice):
        return _has_load(expr.start) or _has_load(expr.stop)
    if isinstance(expr, Call):
        return _has_load(expr.func) or any(map(_has_load, expr.args))
    return False


def _changes_nothing(func: Any) -> bool:
    # Dynamo reaches its helpers through the torch modules it imports as
    # `__import_torch...` globals.
    return (
        isinstance(func, Attr)
        and func.name in _CALLS_THAT_CHANGE_NOTHING
        and isinstance(func.base, Glob)
        and func.base.name.startswith("__import_torch")
    )


def _resolve(expr: Any, self_obj: Any, memo: dict[int, Any]) -> Any:
    """``expr`` with every module reached from ``self`` through ``_modules``,
    and those modules' ``_parameters`` and ``_buffers`` dicts, replaced by
    the object itself."""
    key = id(expr)
    if key in memo:
        return memo[key]

    def sub(e: Any) -> Any:
        return _unwrap(_resolve(e, self_obj, memo))

    out = expr
    if isinstance(expr, Arg) and expr.name == "self":
        out = _Module(self_obj)
    elif isinstance(expr, Attr):
        base = _resolve(expr.base, self_obj, memo)
        if isinstance(base, _Module) and expr.name == "_modules":
            out = _ModuleDict(base.module._modules)
        elif isinstance(base, _Module) and expr.name in _FIXED_DICTS:
            out = Const(getattr(base.module, expr.name))
        else:
            out = Attr(_unwrap(base), expr.name)
    elif isinstance(expr, Item):
        base = _resolve(expr.base, self_obj, memo)
        key_expr = sub(expr.key)
        if isinstance(base, _ModuleDict) and isinstance(key_expr, Const):
            if key_expr.value not in base.modules:
                raise Unsupported(f"no submodule {key_expr.value!r}")
            out = _Module(base.modules[key_expr.value])
        else:
            out = Item(_unwrap(base), key_expr)
    elif isinstance(expr, Call):
        out = Call(sub(expr.func), tuple(sub(a) for a in expr.args))
    elif isinstance(expr, (Tuple, BuildList)):
        out = type(expr)(tuple(sub(a) for a in expr.items))
    elif isinstance(expr, Slice):
        out = Slice(sub(expr.start), sub(expr.stop))
    memo[key] = out
    return out


@dataclasses.dataclass(frozen=True)
class _Module:
    module: Any


@dataclasses.dataclass(frozen=True)
class _ModuleDict:
    modules: Any


def _unwrap(expr: Any) -> Any:
    if isinstance(expr, _Module):
        return Const(expr.module)
    if isinstance(expr, _ModuleDict):
        return Const(expr.modules)
    return expr


class _Writer:
    def __init__(self, glob_names: set[str]) -> None:
        self.consts: dict[str, Any] = {}
        self._const_names: dict[int, str] = {}
        self._glob_names = glob_names

    def const(self, value: Any) -> str:
        if type(value) in _LITERALS and (
            type(value) is not float or math.isfinite(value)
        ):
            return repr(value)
        name = self._const_names.get(id(value))
        if name is None:
            name = f"__lean_c{len(self.consts)}"
            if name in self._glob_names:
                raise Unsupported(f"global {name} exists")
            self._const_names[id(value)] = name
            self.consts[name] = value
        return name

    def key(self, e: Any) -> str:
        if isinstance(e, Slice):
            return f"{self.expr(e.start)}:{self.expr(e.stop)}"
        return self.expr(e)

    def expr(self, e: Any) -> str:
        if isinstance(e, Const):
            return self.const(e.value)
        if isinstance(e, Arg):
            return e.name
        if isinstance(e, Glob):
            return e.name
        if isinstance(e, Var):
            return f"__lean_v{e.index}"
        if isinstance(e, Attr):
            if not e.name.isidentifier():
                raise Unsupported(f"attribute {e.name!r}")
            return f"{self.expr(e.base)}.{e.name}"
        if isinstance(e, Item):
            return f"{self.expr(e.base)}[{self.key(e.key)}]"
        if isinstance(e, Slice):
            return f"{self.const(slice)}({self.expr(e.start)}, {self.expr(e.stop)})"
        if isinstance(e, Tuple):
            inner = "".join(f"{self.expr(a)}, " for a in e.items)
            return f"({inner})"
        if isinstance(e, BuildList):
            return "[" + ", ".join(self.expr(a) for a in e.items) + "]"
        if isinstance(e, Call):
            args = ", ".join(self.expr(a) for a in e.args)
            return f"{self.expr(e.func)}({args})"
        raise Unsupported(f"expression {type(e).__name__}")


def write(program: Program, self_obj: Any, glob_names: set[str]) -> tuple[str, dict]:
    """Python source of ``program`` with ``self_obj``'s module tree resolved,
    and the objects its source names."""
    memo: dict[int, Any] = {}
    writer = _Writer(glob_names)

    def sub(e: Any) -> Any:
        return _unwrap(_resolve(e, self_obj, memo))

    lines = [f"def __lean_forward({', '.join(program.arg_names)}):"]
    lines.append(f"    if self is not {writer.const(self_obj)}:")
    lines.append("        raise RuntimeError('lean forward called on another module')")
    for stmt in program.statements:
        kind = stmt[0]
        if kind == "assign":
            _, var, expr = stmt
            resolved = _resolve(expr, self_obj, memo)
            if isinstance(resolved, (_Module, _ModuleDict)) or (
                isinstance(resolved, Const) and isinstance(expr, (Attr, Item))
            ):
                # A load of the module tree, read once here.
                memo[id(var)] = resolved
                continue
            lines.append(f"    {writer.expr(var)} = {writer.expr(_unwrap(resolved))}")
        elif kind == "expr":
            lines.append(f"    {writer.expr(sub(stmt[1]))}")
        elif kind == "setitem":
            _, container, key, value = stmt
            target = f"{writer.expr(sub(container))}[{writer.key(sub(key))}]"
            lines.append(f"    {target} = {writer.expr(sub(value))}")
        else:
            lines.append(f"    return {writer.expr(sub(stmt[1]))}")
    return "\n".join(lines) + "\n", writer.consts


def lean_function(fn: types.FunctionType, self_obj: Any) -> Callable[..., Any]:
    """``fn`` (a Dynamo-transformed forward of ``self_obj``) written again
    with ``self_obj``'s module tree resolved. Same signature and defaults."""
    if fn.__closure__:
        raise Unsupported("closure")
    program = read(fn.__code__)
    if not program.arg_names or program.arg_names[0] != "self":
        raise Unsupported("first argument is not self")
    globals_read = {
        ins.argval
        for ins in dis.get_instructions(fn.__code__)
        if ins.opname == "LOAD_GLOBAL"
    }
    shadowed = set(program.arg_names) & globals_read
    if shadowed:
        raise Unsupported(f"globals named like arguments: {sorted(shadowed)}")
    source, consts = write(program, self_obj, set(fn.__globals__))
    # Built on fn's own globals, so a global the forward reads is read when it
    # runs; the resolved objects come in as the factory's parameters.
    factory = f"def __lean_make({', '.join(consts)}):\n"
    factory += "".join(f"    {line}\n" for line in source.splitlines())
    factory += "    return __lean_forward\n"
    made: dict[str, Any] = {}
    exec(
        compile(factory, f"<lean {fn.__code__.co_qualname}>", "exec"),
        fn.__globals__,
        made,
    )
    lean = made["__lean_make"](*consts.values())
    lean.__defaults__ = fn.__defaults__
    lean.__lean_source__ = source
    return lean


def install(model: Any) -> int:
    """Replace the AOT-compiled forward (``aot_compiled_fn.fn``) of every
    module of ``model`` that has one with :func:`lean_function` of it, and
    return how many it replaced. Run it once the model's graphs are compiled
    or loaded: vLLM sets ``aot_compiled_fn`` at the first call. A forward it
    cannot rewrite keeps the original, with a warning: both compute the
    same values, the original only costs more host time."""
    replaced = 0
    for module in model.modules():
        aot = getattr(module, "aot_compiled_fn", None)
        if aot is None:
            continue
        fn = getattr(aot, "fn", None)
        if getattr(fn, "__lean_source__", None) is not None:
            continue
        name = type(module).__name__
        try:
            if not isinstance(fn, types.FunctionType):
                raise Unsupported("the AOT forward is not a function")
            aot.fn = lean_function(fn, module)
        except Unsupported as e:
            logger.warning("Lean AOT forward: %s keeps its forward: %s", name, e)
            continue
        except Exception:
            # Building the copy failed in a way the reader did not foresee;
            # the original computes the same values.
            logger.warning(
                "Lean AOT forward: %s keeps its forward", name, exc_info=True
            )
            continue
        replaced += 1
    return replaced
