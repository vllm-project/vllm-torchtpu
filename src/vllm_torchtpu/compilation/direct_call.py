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
"""Small per-step compiled programs, called without Dynamo's per-call wrapper.

A ``torch.compile`` entry pays Dynamo's frame evaluation on every call (eval
frame swap, config patching, cache lookup, guard check) before it reaches the
compiled program. A decode step calls several such programs on the serving
thread.

``direct_compile`` compiles like ``torch.compile(fullgraph=True,
dynamic=False)``, captures the bytecode Dynamo generates for each
specialization (vLLM's ``TorchCompileWithNoGuardsWrapper`` does the same for
the model forward) and keys it by everything a ``dynamic=False`` trace of a
function of its arguments specializes on: each tensor's type, shape,
strides, dtype, device, ``requires_grad`` and whether it is an inference
tensor, which arguments are the same tensor, the values of plain Python
arguments and the grad mode. A call with a known key
runs that bytecode directly; any other call goes through ``torch.compile``.

What the key does not cover, and a wrapped function must therefore not
depend on: state other than its arguments and module constants (attributes,
globals that change), global modes other than grad mode (inference mode,
autocast, default dtype), and two different tensor arguments sharing
storage. Mutating an input in place is fine: the compiled callable writes it
back.
"""

import functools
import types
from collections.abc import Callable
from typing import Any

import torch
from torch._dynamo.convert_frame import register_bytecode_hook

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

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


def _value_key(value: Any, tensor_ids: list[int]) -> Any:
    """Hashable specialization key of one argument, or raise TypeError."""
    if isinstance(value, torch.Tensor):
        alias = tensor_ids.index(id(value)) if id(value) in tensor_ids else -1
        tensor_ids.append(id(value))
        return (
            type(value),
            tuple(value.shape),
            value.stride(),
            value.dtype,
            value.device,
            value.requires_grad,
            value.is_inference(),
            alias,
        )
    if value is None or isinstance(value, (bool, int, float, str, torch.dtype)):
        return (type(value), value)
    if isinstance(value, (tuple, list)):
        return (type(value), tuple(_value_key(v, tensor_ids) for v in value))
    raise TypeError(type(value))


def _call_key(args: tuple[Any, ...]) -> tuple | None:
    tensor_ids: list[int] = []
    try:
        values = tuple(_value_key(a, tensor_ids) for a in args)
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

    def __call__(self, *args: Any) -> Any:
        if torch.compiler.is_compiling():
            # Inside another compiled program: trace the body into it. The
            # captured bytecode calls a compiled function Dynamo will not inline.
            return self._fn(*args)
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
        fn = self._fn
        if key is None:
            return out
        # Exactly one new specialization of this function was compiled for
        # this call: its bytecode serves every later call with the same key.
        if len(codes) == 1:
            if not self._direct:
                logger.info(
                    "direct call: %s runs its compiled specializations directly",
                    fn.__qualname__,
                )
            self._direct[key] = types.FunctionType(
                codes[0], fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
            )
        elif not codes:
            # It reused a Dynamo entry compiled for another key: such calls
            # keep going through torch.compile.
            logger.info_once(
                "direct call: %s has calls that reuse a Dynamo entry of another "
                "key; they go through torch.compile",
                fn.__qualname__,
            )
        return out


def direct_compile(fn: Callable | None = None, **compile_kwargs: Any) -> Any:
    """Decorator form of ``DirectCompiled``."""
    if fn is None:
        return functools.partial(direct_compile, **compile_kwargs)
    return DirectCompiled(fn, **compile_kwargs)


class DirectMethod:
    """Method form of ``direct_compile``: each instance gets a
    ``DirectCompiled`` of the method bound to it, built at its first call.

    The key covers the arguments only, so the method may read instance state
    only where that state is fixed before the method is first called.
    """

    def __init__(self, fn: Callable, **compile_kwargs: Any) -> None:
        self._fn = fn
        self._compile_kwargs = compile_kwargs
        self._attr = f"_direct_{fn.__name__}"
        functools.update_wrapper(self, fn)

    def __set_name__(self, owner: type, name: str) -> None:
        self._attr = f"_direct_{name}"

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        program = obj.__dict__.get(self._attr)
        if program is None:
            fn = self._fn

            def bound(*args: Any) -> Any:
                return fn(obj, *args)

            # Its own code object, so each method keeps its own Dynamo cache.
            code = bound.__code__.replace(
                co_name=fn.__name__, co_qualname=fn.__qualname__
            )
            bound = types.FunctionType(
                code, bound.__globals__, fn.__name__, None, bound.__closure__
            )
            program = DirectCompiled(bound, **self._compile_kwargs)
            obj.__dict__[self._attr] = program
        return program

    def __call__(self, obj: Any, *args: Any) -> Any:
        """``Class.method(obj, ...)``, as for a plain method."""
        return self.__get__(obj)(*args)


def direct_compile_method(**compile_kwargs: Any) -> Callable[[Callable], Any]:
    """Decorator form of ``DirectMethod``."""
    return functools.partial(DirectMethod, **compile_kwargs)
