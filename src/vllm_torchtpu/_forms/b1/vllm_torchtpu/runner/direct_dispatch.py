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
rebuilt after each such call. A direct call also counts the calls where a
later entry's guards pass too (dynamo runs its most recently used entry there,
this module the first in its list).

Only the labels in ``ALLOWED`` (audited decode-step helpers) can be decorated.
A site whose entries call more than one graph or resume after a graph break,
or whose first entry is registered with grad enabled, stays on torch.compile.
The ``check`` modes run every call through torch.compile and compare entries
(see ``site``).
"""

import functools
import types
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Label -> [direct calls, dynamo calls, direct calls where several entries
# passed, check-mode calls compared, check-mode calls whose entry differed from
# the one dynamo ran].
STATS: dict[str, list[int]] = {}
# The decode step's audited call sites: graph-break-free torch.compile'd helpers
# called on the step thread under no_grad (``site`` refuses any other label).
ALLOWED = frozenset(
    {
        "staged_walk_products",
        "fused_step_inputs",
        "glue_pre",
        "glue_pre_identity",
        "subtract_num_rejected_rows",
        "compute_selected_candidates",
        "verify_candidates",
        "glue_post_verify",
        "async_seed_inputs",
        "draft_gather_positions",
        "draft_propose_token",
        "glue_assemble",
    }
)
_MODES = ("1", "check", "checkfault")
_LOG_EVERY = 200_000


def _mode() -> str:
    return envs.VLLM_TPU_DIRECT_DISPATCH


def site(label: str, *, mode: str | None = None):
    """Decorates a ``torch.compile`` result of an allowed call site; returns it
    unchanged unless VLLM_TPU_DIRECT_DISPATCH is set when the decorator runs
    (module import). ``mode`` overrides the knob (tests; ``fault`` there runs
    the first entry with no guard check, the planted control).

    ``1``: direct calls. ``check``: every call runs through torch.compile and
    the entry this module would have run is compared with the one dynamo ran
    (dynamo moves the entry it runs to the front of its cache list).
    ``checkfault``: as ``check`` with this module's choice made without the
    guard check, so a real step mix shows mismatches."""

    def deco(compiled):
        m = _mode() if mode is None else mode
        impl = getattr(compiled, "_torchdynamo_orig_callable", None)
        if m in ("", "0") or not isinstance(impl, types.FunctionType):
            return compiled
        if label not in ALLOWED:
            raise ValueError(f"direct dispatch: {label!r} is not an audited call site")
        if m not in _MODES and not (mode is not None and m == "fault"):
            raise ValueError(f"VLLM_TPU_DIRECT_DISPATCH={m!r}: expected one of {_MODES}")
        import torch
        from torch._C._dynamo.eval_frame import _debug_get_cache_entry_list

        code = impl.__code__
        names = code.co_varnames[: code.co_argcount]
        nargs = len(names)
        checking = m in ("check", "checkfault")
        guarded = m not in ("fault", "checkfault")
        # (guard manager, transformed bytecode as a function, its code) per
        # cache entry, in dynamo's order at the last refresh.
        entries: list[tuple[Any, types.FunctionType, types.CodeType]] = []
        refused: list[str] = []
        stats = STATS.setdefault(label, [0, 0, 0, 0, 0])

        def refresh() -> None:
            ents = _debug_get_cache_entry_list(code)
            for e in ents:
                fns = [n for n in e.code.co_names if n.startswith("__compiled_fn")]
                if len(fns) != 1 or any("__resume_at" in n for n in e.code.co_names):
                    refused.append(f"entry calls {len(fns)} graphs or resumes after a graph break")
            if torch.is_grad_enabled() and not torch.is_inference_mode_enabled():
                refused.append("registered with grad enabled")
            if refused:
                entries.clear()
                logger.warning("q38 DIRECT DISPATCH site=%s refused: %s", label, refused[0])
                return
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
                    e.code,
                )
                for e in ents
            ]

        def choose(frame):
            """Index of the entry this module runs for the arguments, or -1."""
            if not guarded:
                return 0
            for k, entry in enumerate(entries):
                if entry[0].check(frame):
                    return k
            return -1

        @functools.wraps(compiled)
        def call(*args, **kwargs):
            if entries and not kwargs and len(args) == nargs:
                frame = dict(zip(names, args))
                k = choose(frame)
                if checking:
                    want = entries[k][2] if k >= 0 else None
                    out = compiled(*args)
                    ran = _debug_get_cache_entry_list(code)
                    stats[3] += 1
                    if want is not None and ran and ran[0].code is not want:
                        stats[4] += 1
                    refresh()
                    if stats[3] % _LOG_EVERY == 0:
                        _log(label, stats, len(entries))
                    return out
                if k >= 0:
                    stats[0] += 1
                    if guarded and any(e[0].check(frame) for e in entries[k + 1 :]):
                        stats[2] += 1
                    if stats[0] % _LOG_EVERY == 0:
                        _log(label, stats, len(entries))
                    return entries[k][1](*args)
            stats[1] += 1
            out = compiled(*args, **kwargs)
            if not refused:
                refresh()
            n = stats[1]
            if n > 1 and n & (n - 1) == 0:
                _log(label, stats, len(entries))
            return out

        call._q38_direct_dispatch = label
        return call

    return deco


def report() -> None:
    """Logs every site's counts (called with the host phase report)."""
    for label, stats in STATS.items():
        _log(label, stats, -1)


def _log(label: str, stats: list[int], n_entries: int) -> None:
    logger.info(
        "q38 DIRECT DISPATCH site=%s direct=%d dynamo=%d several_passed=%d "
        "checked=%d mismatched=%d entries=%d",
        label,
        stats[0],
        stats[1],
        stats[2],
        stats[3],
        stats[4],
        n_entries,
    )
