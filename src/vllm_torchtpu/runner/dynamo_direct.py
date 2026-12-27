# SPDX-License-Identifier: Apache-2.0
"""TPU_HOST_DYNAMO_DIRECT: run a torch.compile'd method's cached Dynamo code
without Dynamo's per-call frame evaluation.

A call to a ``@torch.compile`` method goes through ``compile_wrapper`` (eval
frame swap, enter/exit hooks: the ``dynamic=False`` config patch), then the
C++ frame callback scans the code's cache entries and evaluates their guards
in turn until one passes, then runs that entry's transformed bytecode (which
calls the compiled graph). At a c16 decode step the two DFlash draft programs
spend ~0.2 ms host time per step in that path ("TorchDynamo Cache Lookup",
guards, ``compile_wrapper``, config change / revert).

``DirectCall`` keeps, per cheap shape key of the arguments, the cache entry
Dynamo itself selected (the only entry whose guards pass on these arguments)
and calls that entry's transformed bytecode as a plain function. Dynamo
guarantees that the transformed code has the same arguments, cells and free
variables as the original code, so it runs with the original function's
globals. The compiled graph, AOTAutograd's runtime wrapper (input-mutation
write-back) and torch_tpu's executable are the same objects as on Dynamo's
path: same programs, same tensors.

Safety: the selected entry's guard manager is evaluated before every direct
call (``verify_every=1``; with N > 1 every N-th call), so a call whose
arguments or global state no longer satisfy that entry's guards goes through
Dynamo (and recompiles if needed) exactly as without the flag. Skipped per
call: the scan of the other entries, ``compile_wrapper``'s bookkeeping and the
``dynamic=False`` config patch, which only matter when Dynamo compiles.
"""

from __future__ import annotations

import types
from typing import Any, Callable

import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Calls that ran the cached code directly / went through Dynamo.
COUNTS = {"direct": 0, "dynamo": 0, "guard_fail": 0}

# Failed resolutions of one key before it stays on Dynamo's path.
_MAX_RESOLVE_TRIES = 2

_SCALARS = (int, float, bool, str, type(None))


def _leaf_key(a: Any) -> Any:
    if isinstance(a, torch.Tensor):
        return (a.shape, a.dtype)
    if isinstance(a, _SCALARS):
        return a
    return type(a)


def arg_key(args: tuple) -> tuple:
    """Cheap key of a call's arguments (args[0], the instance, excluded):
    shapes and dtypes of tensors, scalars by value, tensors one level inside
    tuples / lists, any other object by type. Only picks which cached entry
    to try: the entry's guards decide whether it applies."""
    key = []
    for a in args[1:]:
        if isinstance(a, (tuple, list)):
            key.append(tuple(_leaf_key(x) for x in a))
        else:
            key.append(_leaf_key(a))
    return tuple(key)


def _cache_entries(code: types.CodeType) -> list:
    from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list

    return _debug_get_cache_entry_list(code)


class DirectCall:
    """Calls ``compiled`` (a ``@torch.compile`` function or method, called
    with the instance as args[0]) through the cached entry Dynamo selected
    for the call's key; see the module docstring."""

    def __init__(self, compiled: Callable[..., Any], verify_every: int = 1):
        orig = getattr(compiled, "_torchdynamo_orig_callable", None)
        if orig is None or not isinstance(orig, types.FunctionType):
            raise TypeError(f"{compiled!r} is not a torch.compile'd function")
        self.compiled = compiled
        self.orig = orig
        self.code = orig.__code__
        if self.code.co_flags & (0x04 | 0x08):  # *args / **kwargs
            raise TypeError("DirectCall needs a fixed positional signature")
        self.names = self.code.co_varnames[: self.code.co_argcount]
        self.verify_every = max(int(verify_every), 1)
        # key -> (function over the entry's code, its guard manager)
        self.entries: dict[tuple, tuple[Callable[..., Any], Any]] = {}
        self.tries: dict[tuple, int] = {}
        self.n = 0

    def _locals(self, args: tuple) -> dict[str, Any]:
        if len(args) != len(self.names):
            raise TypeError(
                f"{self.orig.__qualname__}: DirectCall takes all "
                f"{len(self.names)} arguments positionally, got {len(args)}"
            )
        return dict(zip(self.names, args))

    def _resolve(self, key: tuple, f_locals: dict[str, Any]) -> bool:
        """Record the one cache entry whose guards pass on `f_locals`."""
        passing = [e for e in _cache_entries(self.code) if e.guard_manager.check(f_locals)]
        if len(passing) != 1:
            self.tries[key] = self.tries.get(key, 0) + 1
            return False
        e = passing[0]
        fn = types.FunctionType(
            e.code,
            self.orig.__globals__,
            self.orig.__name__,
            self.orig.__defaults__,
            self.orig.__closure__,
        )
        self.entries[key] = (fn, e.guard_manager)
        self.tries.pop(key, None)
        return True

    def __call__(self, *args: Any) -> Any:
        key = arg_key(args)
        hit = self.entries.get(key)
        if hit is not None:
            fn, guards = hit
            self.n += 1
            if self.n % self.verify_every == 0 and not guards.check(self._locals(args)):
                del self.entries[key]
                COUNTS["guard_fail"] += 1
                return self._dynamo(key, args)
            COUNTS["direct"] += 1
            return fn(*args)
        return self._dynamo(key, args)

    def _dynamo(self, key: tuple, args: tuple) -> Any:
        """Dynamo's path; then record the entry it has for this key (before
        the call when the entry already exists, after it when the call
        compiled it). Guards are evaluated on the call's arguments before
        the call, since the call may mutate state the guards read."""
        COUNTS["dynamo"] += 1
        if self.tries.get(key, 0) >= _MAX_RESOLVE_TRIES:
            return self.compiled(*args)
        f_locals = self._locals(args)
        if self._resolve(key, f_locals):
            return self.entries[key][0](*args)
        out = self.compiled(*args)
        self._resolve(key, f_locals)
        return out


def direct_method(owner: Any, name: str, verify_every: int = 1) -> DirectCall:
    """The `DirectCall` of ``type(owner).<name>``, cached on `owner`."""
    cache = owner.__dict__.setdefault("_dynamo_direct_calls", {})
    dc = cache.get(name)
    if dc is None:
        dc = cache[name] = DirectCall(getattr(type(owner), name), verify_every)
    return dc


class _FunctionDirectCall(DirectCall):
    """`DirectCall` of a module-level ``@torch.compile`` function: every
    argument is part of the key, and a call that cannot run directly goes
    through ``fallback`` (default: the compiled function itself)."""

    def __init__(self, compiled: Callable[..., Any], fallback: Callable[..., Any] | None):
        super().__init__(compiled)
        self.fallback = fallback if fallback is not None else compiled

    def __call__(self, *args: Any) -> Any:
        missing = len(self.names) - len(args)
        if missing > 0 and self.orig.__defaults__ and missing <= len(self.orig.__defaults__):
            # Omitted trailing arguments take their defaults (the values
            # Dynamo bound when it traced the call).
            args = args + self.orig.__defaults__[len(self.orig.__defaults__) - missing :]
        key = arg_key((None, *args))
        hit = self.entries.get(key)
        if hit is not None:
            fn, guards = hit
            self.n += 1
            if self.n % self.verify_every == 0 and not guards.check(self._locals(args)):
                del self.entries[key]
                COUNTS["guard_fail"] += 1
                return self._dynamo(key, args)
            COUNTS["direct"] += 1
            return fn(*args)
        return self._dynamo(key, args)

    def _dynamo(self, key: tuple, args: tuple) -> Any:
        COUNTS["dynamo"] += 1
        if self.tries.get(key, 0) >= _MAX_RESOLVE_TRIES:
            return self.fallback(*args)
        f_locals = self._locals(args)
        if self._resolve(key, f_locals):
            return self.entries[key][0](*args)
        out = self.fallback(*args)
        self._resolve(key, f_locals)
        return out


_FUNCTION_CALLS: dict[int, _FunctionDirectCall] = {}


def direct_function(
    compiled: Callable[..., Any], fallback: Callable[..., Any] | None = None
) -> Callable[..., Any]:
    """The cached `DirectCall` of a module-level ``@torch.compile`` function
    (all arguments positional). ``fallback(*args)`` runs a call that cannot
    run directly (default: ``compiled``)."""
    dc = _FUNCTION_CALLS.get(id(compiled))
    if dc is None or dc.compiled is not compiled:
        dc = _FUNCTION_CALLS[id(compiled)] = _FunctionDirectCall(compiled, fallback)
    else:
        dc.fallback = fallback if fallback is not None else compiled
    return dc
