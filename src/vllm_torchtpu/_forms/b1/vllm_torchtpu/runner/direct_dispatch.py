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
runs after its guards pass. Any call that no entry's guards accept, or whose
arguments do not bind to the function's parameters, goes through
``torch.compile`` unchanged (it may compile a new entry); the entry list is
rebuilt after each such call. Entries are kept most recently run first, as
dynamo keeps them, so the steady state checks one entry's guards a call.

Only the labels in ``ALLOWED`` (audited decode-step helpers) can be decorated.
A site whose entries call more than one graph or resume after a graph break
stays on torch.compile. Grad mode needs no check of its own: each entry's
guard manager holds dynamo's global-state guard (grad mode among it) and the
requires_grad of every tensor input, so a call reaches only an entry compiled
for its grad state (execute_model's helpers run under no_grad, sample_tokens'
with grad enabled).
The ``check`` modes run every call through torch.compile and compare entries
(see ``site``).
"""

import functools
import inspect
import types
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Label -> [direct calls, dynamo calls, check-mode calls where several entries'
# guards passed, check-mode calls compared, check-mode calls whose entry
# differed from the one dynamo ran, check-mode calls where the planted control
# (the most recent entry, no guard check) differed from it, check-mode calls
# whose chosen entry's guards were run again with grad mode flipped, and those
# where the flipped check passed (has to stay 0)].
STATS: dict[str, list[int]] = {}
# The decode step's audited call sites: graph-break-free torch.compile'd helpers
# called on the step thread (``site`` refuses any other label).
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
_MODES = ("1", "check")
# A site logs its counts every _LOG_EVERY direct (or checked) calls and at
# every power of two of its dynamo calls.
_LOG_EVERY = 20_000


def _mode() -> str:
    return envs.VLLM_TPU_DIRECT_DISPATCH


def site(label: str, *, mode: str | None = None):
    """Decorates a ``torch.compile`` result of an allowed call site; returns it
    unchanged unless VLLM_TPU_DIRECT_DISPATCH is set when the decorator runs
    (module import). ``mode`` overrides the knob (tests; ``fault`` there runs
    the first entry with no guard check, the planted control).

    ``1``: direct calls. ``check``: every call runs through torch.compile and
    the entry this module would have run is compared with the one dynamo ran
    (dynamo moves the entry it runs to the front of its cache list); on the
    same calls the planted control, the most recently run entry taken with no
    guard check, is compared too and has to differ whenever the step mix
    switches entries; and the chosen entry's guards run again with grad mode
    flipped, which they have to refuse."""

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
        if code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS):
            raise ValueError(f"direct dispatch: {label!r} takes *args or **kwargs")
        pos = code.co_varnames[: code.co_argcount]
        kwonly = code.co_varnames[
            code.co_argcount : code.co_argcount + code.co_kwonlyargcount
        ]
        defaults = impl.__defaults__ or ()
        first_default = len(pos) - len(defaults)
        kwdefaults = impl.__kwdefaults__ or {}
        simple = not kwonly
        checking = m == "check"
        guarded = m != "fault"
        # (guard manager, transformed bytecode as a function, its code) per
        # cache entry, most recently run first (dynamo's order).
        entries: list[tuple[Any, types.FunctionType, types.CodeType]] = []
        refused: list[str] = []
        # Grad modes this site has registered entries under (logged once each).
        registered: set[bool] = set()
        stats = STATS.setdefault(label, [0] * 8)

        def refresh() -> None:
            ents = _debug_get_cache_entry_list(code)
            for e in ents:
                fns = [n for n in e.code.co_names if n.startswith("__compiled_fn")]
                if len(fns) != 1 or any("__resume_at" in n for n in e.code.co_names):
                    refused.append(f"entry calls {len(fns)} graphs or resumes after a graph break")
            if refused:
                entries.clear()
                logger.warning("q38 DIRECT DISPATCH site=%s refused: %s", label, refused[0])
                return
            if ents and torch.is_grad_enabled() not in registered:
                registered.add(torch.is_grad_enabled())
                logger.info(
                    "q38 DIRECT DISPATCH site=%s registered entries=%d grad_enabled=%s "
                    "inference_mode=%s",
                    label,
                    len(ents),
                    torch.is_grad_enabled(),
                    torch.is_inference_mode_enabled(),
                )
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
            for _, fn, _ in entries:
                fn.__kwdefaults__ = impl.__kwdefaults__

        def bind(args, kwargs):
            """The frame's arguments by name, as dynamo's guards read them, or
            None when the call does not bind."""
            n = len(args)
            if simple and not kwargs and n == len(pos):
                return dict(zip(pos, args))
            if n > len(pos):
                return None
            frame = dict(zip(pos, args))
            for k, v in kwargs.items():
                if k in frame or (k not in pos and k not in kwonly):
                    return None
                frame[k] = v
            for i in range(n, len(pos)):
                name = pos[i]
                if name not in frame:
                    if i < first_default:
                        return None
                    frame[name] = defaults[i - first_default]
            for name in kwonly:
                if name not in frame:
                    if name not in kwdefaults:
                        return None
                    frame[name] = kwdefaults[name]
            return frame

        def choose(frame):
            """Index of the entry this module runs for the arguments, or -1."""
            if not guarded:
                return 0
            for k, entry in enumerate(entries):
                if entry[0].check(frame):
                    return k
            return -1

        grad_on = torch.is_grad_enabled
        inference = torch.is_inference_mode_enabled
        set_grad = torch.set_grad_enabled

        @functools.wraps(compiled)
        def call(*args, **kwargs):
            frame = bind(args, kwargs) if entries else None
            if frame is not None:
                k = choose(frame)
                if checking:
                    want = entries[k][2] if k >= 0 else None
                    planted = entries[0][2]
                    if k >= 0 and any(e[0].check(frame) for e in entries[k + 1 :]):
                        stats[2] += 1
                    if k >= 0 and not inference():
                        # Planted grad-mode fault: the entry's guards, run under
                        # the opposite grad mode, have to refuse it.
                        with set_grad(not grad_on()):
                            flipped = entries[k][0].check(frame)
                        stats[6] += 1
                        if flipped:
                            stats[7] += 1
                    out = compiled(*args, **kwargs)
                    ran = _debug_get_cache_entry_list(code)
                    stats[3] += 1
                    if want is not None and ran and ran[0].code is not want:
                        stats[4] += 1
                    if ran and ran[0].code is not planted:
                        stats[5] += 1
                    refresh()
                    if stats[3] % _LOG_EVERY == 0:
                        _log(label, stats, len(entries))
                    return out
                if k >= 0:
                    stats[0] += 1
                    if k:
                        # Most recently run first, as dynamo orders its entries.
                        entries.insert(0, entries.pop(k))
                    if stats[0] % _LOG_EVERY == 0:
                        _log(label, stats, len(entries))
                    return entries[0][1](*args, **kwargs)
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


def _log(label: str, stats: list[int], n_entries: int) -> None:
    logger.info(
        "q38 DIRECT DISPATCH site=%s direct=%d dynamo=%d several_passed=%d "
        "checked=%d mismatched=%d planted_mismatched=%d grad_flipped=%d "
        "grad_flip_passed=%d entries=%d",
        label,
        *stats,
        n_entries,
    )
