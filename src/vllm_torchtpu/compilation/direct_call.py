# SPDX-License-Identifier: Apache-2.0
"""Run a torch.compile'd region's cached code without dynamo's call wrapper.

Calling a ``torch.compile``'d function goes through dynamo's Python call
wrapper (eval-frame callback install and restore, enter/exit hooks, dispatch
key guards) before its C++ guard check selects a cache entry. For the small
per-step regions of a decode step that wrapper costs more host time than the
guard check and the compiled call together.

``DirectCompiledCall`` keeps dynamo's guards: on every call it walks the
region's live cache entries (the most recent hit first), evaluates each
entry's own guard manager on the call's arguments, and runs the first matching
entry's transformed bytecode as a plain function. Only a call that no entry
accepts goes through the ``torch.compile`` wrapper, which compiles, recompiles
or raises as it always does, so warmup, recompiles and errors are dynamo's own.
"""

import functools
import inspect
import types
from collections.abc import Callable
from typing import Any

import torch
import torch._dynamo.eval_frame

from vllm_torchtpu import envs

# None until first use, then VLLM_TPU_DIRECT_COMPILED_CALLS.
_enabled: bool | None = None


def _direct_calls_enabled() -> bool:
    global _enabled
    if _enabled is None:
        _enabled = bool(envs.VLLM_TPU_DIRECT_COMPILED_CALLS)
    return _enabled


class _RegionCache:
    """What a direct call reads from dynamo for one compiled region.

    Built on the first enabled call: with the switch off, nothing here (all
    of it torch-internal) is touched.
    """

    def __init__(self, compiled: Callable[..., Any]) -> None:
        from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list
        from torch._dynamo.eval_frame import innermost_backend
        from torch._dynamo.guards import DeletedGuardManagerWrapper

        fn = compiled._torchdynamo_orig_callable  # type: ignore[attr-defined]
        if not isinstance(fn, types.FunctionType):
            raise TypeError(f"expected a compiled Python function, got {fn!r}")
        code = fn.__code__
        # The dynamo callback is a closure cell of torch.compile's wrapper; its
        # innermost backend is what dynamo records on the cache entries it adds.
        wrapper_cells = dict(
            zip(compiled.__code__.co_freevars, compiled.__closure__ or ())
        )
        self.backend = innermost_backend(wrapper_cells["callback"].cell_contents)
        self.entries = functools.partial(_debug_get_cache_entry_list, code)
        self.deleted = DeletedGuardManagerWrapper
        self.fn = fn
        self.signature = inspect.signature(fn)
        self.positional = code.co_varnames[: code.co_argcount]
        self.varargs = (
            code.co_varnames[code.co_argcount + code.co_kwonlyargcount]
            if code.co_flags & inspect.CO_VARARGS
            else None
        )
        self.closure = dict(zip(code.co_freevars, fn.__closure__ or ()))

    def frame_locals(self, args: tuple, kwargs: dict) -> dict[str, Any]:
        """The locals dynamo's guards read: the bound arguments and free vars."""
        npos = len(self.positional)
        if not kwargs and len(args) == npos and self.varargs is None:
            f_locals = dict(zip(self.positional, args))
        elif (
            not kwargs
            and len(args) >= npos
            and self.varargs is not None
            and not self.fn.__code__.co_kwonlyargcount
        ):
            f_locals = dict(zip(self.positional, args))
            f_locals[self.varargs] = args[npos:]
        else:
            bound = self.signature.bind(*args, **kwargs)
            bound.apply_defaults()
            f_locals = dict(bound.arguments)
        for name, cell in self.closure.items():
            f_locals[name] = cell.cell_contents
        return f_locals

    def as_function(self, code: types.CodeType) -> types.FunctionType:
        fn = self.fn
        direct = types.FunctionType(
            code, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__
        )
        direct.__kwdefaults__ = fn.__kwdefaults__
        return direct


class DirectCompiledCall:
    """A ``torch.compile`` wrapper whose cache hits skip dynamo's call wrapper.

    Wraps the function ``torch.compile`` returned (with ``fullgraph=True``: a
    cache entry's code is then the whole region). Usable as a decorator on a
    method: it binds like a function, and inside another region's trace the
    call goes to ``torch.compile``'s wrapper, which dynamo inlines.
    """

    def __init__(self, compiled: Callable[..., Any]) -> None:
        functools.update_wrapper(self, compiled, updated=())
        # As on torch.compile's wrapper: the plain Python function.
        self.__wrapped__ = compiled.__wrapped__  # type: ignore[attr-defined]
        self._compiled = compiled
        self._region: _RegionCache | None = None
        self._direct: dict[types.CodeType, types.FunctionType] = {}
        self._last_code: types.CodeType | None = None

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        # A partial, not a bound method: dynamo traces through a partial.
        return self if obj is None else functools.partial(self, obj)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if (
            not _direct_calls_enabled()
            or torch.compiler.is_compiling()
            # A non-default stance (force_eager, ...) is applied by the wrapper.
            or torch._dynamo.eval_frame._stance.stance != "default"
        ):
            return self._compiled(*args, **kwargs)
        region = self._region
        if region is None:
            region = self._region = _RegionCache(self._compiled)
        f_locals = region.frame_locals(args, kwargs)
        entries = region.entries()
        # Most recently used first, as dynamo's own lookup orders them.
        last = self._last_code
        if last is not None:
            entries.sort(key=lambda e: e.code is not last)
        for entry in entries:
            guard_manager = entry.guard_manager
            if (
                entry.backend is region.backend
                and not isinstance(guard_manager, region.deleted)
                and guard_manager.check(f_locals)
            ):
                code = self._last_code = entry.code
                direct = self._direct.get(code)
                if direct is None:
                    direct = self._direct[code] = region.as_function(code)
                return direct(*args, **kwargs)
        # Forget the code of entries dynamo dropped (a reset, an invalidation).
        live = {entry.code for entry in entries}
        self._direct = {c: f for c, f in self._direct.items() if c in live}
        return self._compiled(*args, **kwargs)


def tpu_compile(fn: Callable[..., Any]) -> DirectCompiledCall:
    """``torch.compile(backend="tpu", fullgraph=True, dynamic=False)`` with
    direct calls on cache hits (see ``DirectCompiledCall``)."""
    return DirectCompiledCall(
        torch.compile(fn, backend="tpu", fullgraph=True, dynamic=False)
    )
