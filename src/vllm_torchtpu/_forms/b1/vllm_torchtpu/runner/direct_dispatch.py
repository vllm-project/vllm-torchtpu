# SPDX-License-Identifier: Apache-2.0
"""Steady-state calls of torch.compile'd helpers run dynamo's compiled code
directly (VLLM_TPU_DIRECT_DISPATCH, default off).

A call through ``torch.compile`` pays dynamo's frame entry before the compiled
code runs: the ``compile_wrapper`` Python, the eval-frame callback swap, the
config patch of ``dynamic=False`` and the guard walk, about 50 us a call on a
VM core where the guard walk is 3 us of it. Once a call site's function has
cache entries, ``site`` checks the arguments against each entry's own guard
manager (the guards dynamo would check, in dynamo's entry order) and runs the
first passing entry's transformed bytecode as a plain function over the
original function's globals, defaults and closure: the same bytecode dynamo
runs after its guards pass. Any call that no entry's guards accept, or that
passes keyword arguments or a different argument count, goes through
``torch.compile`` unchanged (it may compile a new entry); the entry list is
rebuilt after each such call.

``check`` mode also evaluates every entry's guards on each direct call and
counts the calls where more than one entry passes (dynamo picks its most
recently used entry there; this module picks the first in its list).
"""

import functools
import types
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Label -> [direct calls, dynamo calls, calls where several entries passed].
STATS: dict[str, list[int]] = {}
_LOG_EVERY = 200_000


def _mode() -> str:
    return envs.VLLM_TPU_DIRECT_DISPATCH


def site(label: str, *, mode: str | None = None):
    """Decorates a ``torch.compile`` result; returns it unchanged unless
    VLLM_TPU_DIRECT_DISPATCH is set when the decorator runs (module import).
    ``mode`` overrides the knob (tests)."""

    def deco(compiled):
        m = _mode() if mode is None else mode
        impl = getattr(compiled, "_torchdynamo_orig_callable", None)
        if not m or m == "0" or not isinstance(impl, types.FunctionType):
            return compiled
        from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list

        code = impl.__code__
        names = code.co_varnames[: code.co_argcount]
        nargs = len(names)
        check = m == "check"
        unguarded = m == "fault"
        # (guard manager, transformed bytecode as a function) per cache entry.
        entries: list[tuple[Any, types.FunctionType]] = []
        stats = STATS.setdefault(label, [0, 0, 0])

        def refresh() -> None:
            entries[:] = [
                (
                    e.guard_manager,
                    types.FunctionType(
                        e.code,
                        impl.__globals__,
                        impl.__name__,
                        impl.__defaults__,
                        impl.__closure__,
                    ),
                )
                for e in _debug_get_cache_entry_list(code)
            ]

        @functools.wraps(compiled)
        def call(*args, **kwargs):
            if entries and not kwargs and len(args) == nargs:
                if unguarded:
                    stats[0] += 1
                    return entries[0][1](*args)
                frame = dict(zip(names, args))
                for k, (guards, fast) in enumerate(entries):
                    if guards.check(frame):
                        stats[0] += 1
                        if check and any(
                            g.check(frame) for g, _ in entries[k + 1 :]
                        ):
                            stats[2] += 1
                        if stats[0] % _LOG_EVERY == 0:
                            _log(label, stats, len(entries))
                        return fast(*args)
            stats[1] += 1
            out = compiled(*args, **kwargs)
            refresh()
            n = stats[1]
            if n > 1 and n & (n - 1) == 0:
                _log(label, stats, len(entries))
            return out

        call._q38_direct_dispatch = label
        return call

    return deco


def _log(label: str, stats: list[int], n_entries: int) -> None:
    logger.info(
        "q38 DIRECT DISPATCH site=%s direct=%d dynamo=%d several_passed=%d entries=%d",
        label,
        stats[0],
        stats[1],
        stats[2],
        n_entries,
    )
