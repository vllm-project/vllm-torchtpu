# SPDX-License-Identifier: Apache-2.0
"""Small per-step compiled programs, called without Dynamo's per-call wrapper.

A ``torch.compile`` entry pays Dynamo's frame evaluation on every call (eval
frame swap, config patching, cache lookup, guard check) before it reaches the
compiled program: on a TPU host about 20 us of a 36-40 us call for a program
of a few ops, against 18 us for the same program called through the
bytecode Dynamo generated for it. A decode step calls several such programs.

``direct_compile`` compiles like ``torch.compile(fullgraph=True,
dynamic=False)``, captures the bytecode Dynamo generates for each
specialization (vLLM's ``TorchCompileWithNoGuardsWrapper`` does the same for
the model forward) and keys it by everything a ``dynamic=False`` trace of a
function of its arguments specializes on: each tensor's shape, strides,
dtype, device and ``requires_grad``, which arguments are the same tensor, the
values of plain Python arguments and the grad mode. A call with a known key
runs that bytecode directly; any other call goes through ``torch.compile``.

What the key does not cover, and a wrapped function must therefore not
depend on: state other than its arguments and module constants (attributes,
globals that change), global modes other than grad mode (autocast, default
dtype), and two different tensor arguments sharing storage. Mutating an
input in place is fine: the compiled callable writes it back.
"""

import functools
import inspect
import types
from collections.abc import Callable
from typing import Any

import torch
from torch._dynamo.convert_frame import register_bytecode_hook

# Bytecode captured while a ``DirectCompiled`` call compiles: (old, new) code.
_captures: list[list[tuple[types.CodeType, types.CodeType]]] = []
_hook_installed = False


def _record_bytecode(old: types.CodeType, new: types.CodeType) -> None:
    if _captures:
        _captures[-1].append((old, new))


def _install_hook() -> None:
    global _hook_installed
    if not _hook_installed:
        register_bytecode_hook(_record_bytecode)
        _hook_installed = True


# Argument types keyed by value; exact types, so a subclass takes the
# isinstance path below and keeps its own type in the key.
_PLAIN_TYPES = frozenset((type(None), bool, int, float, str, torch.dtype))


def _value_key(value: Any, tensor_ids: dict[int, int]) -> Any:
    """Hashable specialization key of one argument, or raise TypeError.

    ``tensor_ids`` numbers the distinct tensors seen so far in the call; a
    tensor seen before keys by its number (which arguments are the same
    tensor), a new one by -1.
    """
    cls = type(value)
    if cls in _PLAIN_TYPES:
        return (cls, value)
    if isinstance(value, torch.Tensor):
        alias = tensor_ids.get(id(value), -1)
        if alias < 0:
            tensor_ids[id(value)] = len(tensor_ids)
        return (
            "T",
            value.shape,
            value.stride(),
            value.dtype,
            value.device,
            value.requires_grad,
            alias,
        )
    if isinstance(value, (bool, int, float, str, torch.dtype)):
        return (cls, value)
    if isinstance(value, (tuple, list)):
        return (cls, tuple([_value_key(v, tensor_ids) for v in value]))
    raise TypeError(cls)


def _call_key(args: tuple[Any, ...]) -> tuple | None:
    tensor_ids: dict[int, int] = {}
    try:
        values = tuple([_value_key(a, tensor_ids) for a in args])
    except TypeError:
        return None
    return (torch.is_grad_enabled(), values)


class DirectCompiled:
    """``torch.compile(fn, fullgraph=True, dynamic=False, **kwargs)`` whose
    compiled specializations run without Dynamo's per-call wrapper."""

    def __init__(self, fn: Callable, **compile_kwargs: Any) -> None:
        _install_hook()
        self._fn = fn
        self._compiled = torch.compile(
            fn, fullgraph=True, dynamic=False, **compile_kwargs
        )
        self._direct: dict[tuple, Callable] = {}
        functools.update_wrapper(self, fn)

    @property
    def num_specializations(self) -> int:
        return len(self._direct)

    def compiled_for(self, *args: Any) -> bool:
        """Whether a call with these arguments runs a compiled specialization
        directly, compiling nothing."""
        key = _call_key(args)
        return key is not None and key in self._direct

    def call_if_compiled(self, *args: Any) -> Any:
        """Run the compiled specialization for these arguments directly, or
        return None, compiling nothing, when there is none. One key build,
        where ``compiled_for`` and the call would build it twice; ``fn``
        must not return None."""
        key = _call_key(args)
        direct = self._direct.get(key) if key is not None else None
        return None if direct is None else direct(*args)

    def __call__(self, *args: Any) -> Any:
        key = _call_key(args)
        direct = self._direct.get(key) if key is not None else None
        if direct is not None:
            return direct(*args)
        _captures.append([])
        try:
            out = self._compiled(*args)
        finally:
            captured = _captures.pop()
        codes = [new for old, new in captured if old is self._fn.__code__]
        # Exactly one new specialization of this function was compiled for
        # this call: its bytecode serves every later call with the same key.
        # (A call that reuses an existing Dynamo entry compiles nothing and
        # keeps going through torch.compile.)
        if key is not None and len(codes) == 1:
            fn = self._fn
            self._direct[key] = types.FunctionType(
                codes[0], fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
            )
        return out


def direct_compile(fn: Callable | None = None, **compile_kwargs: Any) -> Any:
    """Decorator form of ``DirectCompiled``."""
    if fn is None:
        return functools.partial(direct_compile, **compile_kwargs)
    return DirectCompiled(fn, **compile_kwargs)


class GuardSelectedCompiled:
    """``torch.compile(fn, fullgraph=True, dynamic=False, **kwargs)`` whose
    compiled entries are selected by Dynamo's own guards and then run without
    Dynamo's per-call wrapper.

    For a function that reads more than its arguments (module attributes, the
    forward context), where ``DirectCompiled``'s argument key cannot tell its
    specializations apart. Each call checks the cached entries' guards, most
    recently used first, against the call's frame locals (arguments and
    closure cells), as Dynamo does before running an entry; a call no entry
    accepts goes through ``torch.compile``.

    Unlike Dynamo's own lookup, the entries are not re-read on every call: an
    entry Dynamo invalidates (an object it guards on by id dies) stays
    selectable until the next miss, and an entry another ``torch.compile`` of
    the same code compiled for a different backend is not told apart, and the
    entries survive ``torch._dynamo.reset()``. Use it for functions compiled
    once, after any reset, over objects that live as long as it does.
    """

    def __init__(self, fn: Callable, **compile_kwargs: Any) -> None:
        code = fn.__code__
        if code.co_kwonlyargcount or code.co_flags & inspect.CO_VARKEYWORDS:
            raise TypeError("only positional parameters are supported")
        self._fn = fn
        self._compiled = torch.compile(
            fn, fullgraph=True, dynamic=False, **compile_kwargs
        )
        self._params = code.co_varnames[: code.co_argcount]
        self._varargs = (
            code.co_varnames[code.co_argcount]
            if code.co_flags & inspect.CO_VARARGS
            else None
        )
        self._cells = tuple(zip(code.co_freevars, fn.__closure__ or ()))
        # (guard check, entry bytecode as a function), most recent first.
        self._entries: list[tuple[Callable[[dict], bool], Callable]] = []
        functools.update_wrapper(self, fn)
        # `torch._dynamo.disable` and `innermost_fn` unwrap to `fn`, as they
        # do for a function torch.compile returns.
        self._torchdynamo_orig_callable = fn
        self._torchdynamo_wrapper_id = id(self)

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        """Bind as a method, like the function it compiles."""
        return self if obj is None else types.MethodType(self, obj)

    def _frame_locals(self, args: tuple[Any, ...]) -> dict[str, Any]:
        n = len(self._params)
        f_locals = {name: cell.cell_contents for name, cell in self._cells}
        f_locals.update(zip(self._params, args))
        if self._varargs is not None:
            f_locals[self._varargs] = args[n:]
        return f_locals

    def __call__(self, *args: Any) -> Any:
        if self._varargs is None and len(args) != len(self._params):
            return self._compiled(*args)
        f_locals = self._frame_locals(args)
        for i, (check, direct) in enumerate(self._entries):
            if check(f_locals):
                if i:
                    self._entries.insert(0, self._entries.pop(i))
                return direct(*args)
        out = self._compiled(*args)
        from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list

        fn = self._fn
        # Every entry of the code object, in Dynamo's order; entries of
        # other closures over the same code fail their closure guards.
        self._entries = [
            (
                entry.guard_manager.root.check,
                types.FunctionType(
                    entry.code,
                    fn.__globals__,
                    fn.__name__,
                    fn.__defaults__,
                    fn.__closure__,
                ),
            )
            for entry in _debug_get_cache_entry_list(fn.__code__)
        ]
        return out
