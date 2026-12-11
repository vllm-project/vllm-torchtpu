# SPDX-License-Identifier: Apache-2.0
"""Host wall time of every compiled-program call on the step thread
(VLLM_TPU_AOT_TIMING, with VLLM_TPU_HOST_PHASES=N).

AOT autograd runs each compiled call through a generated runtime wrapper
(``_runtime_wrapper``: input-mutation version bumps, the compiled executable's
launch, then the generated mutation epilogue ``_apply_mutations``, one
``copy_`` a mutated input). ``install`` wraps both generated functions as torch
builds them, so it has to run before the first compile or cache load of the
process. Each call adds its wall time (the runtime wrapper's, and the
epilogue's within it) to its call site and to the host phase that the next
``host_phases.mark`` closes. Every N steps each rank logs an ``AOTTIME`` line
(calls, runtime-wrapper us and epilogue us a step, by phase and by call site),
and rank 0 logs one ``AOTSITE`` line a call site with its mutated inputs
(shape, dtype, bytes, whether a view, and whether the same tensor object comes
back on the next call).

Call sites wrapped with ``timed`` (or timing themselves with ``call_done``)
also report each compiled call whole, dynamo's frame and guards and the
wrappers outside the runtime wrapper included. Each host phase's on-CPU time
of the step thread (``time.thread_time_ns`` at every mark) goes in an
``AOTCPU`` line beside the AOTTIME line; the phase's wall time minus it is the
time the thread spent off CPU (waiting for the GIL, a lock or a device read).

The timing wrappers are generated through torch's own
``_compile_and_exec_source``, so their code objects carry a file name under
torch/_functorch and dynamo skips their frames as it skips the generated
functions they wrap (the eval-frame hook stays active inside a compiled call),
and they call no Python function of their own: builtins, attribute reads and
list updates only.
"""

import functools
import os
import sys
import threading
import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_installed = False
# True once installed: call sites outside compiled code time themselves
# (``call_done``).
CALLS_ON = False
_orig = None
_rank = -1
# Thread ident of the step thread (set at each begin_step); calls on other
# threads only count in their site's slot 4.
_main = [0]
# One entry a runtime wrapper call in flight on the step thread: its epilogue ns.
_stack: list[int] = []
# (site, rw ns, epilogue ns) since the last host phase mark.
_pend: list[tuple[list, int, int]] = []
# Host phase -> [calls, rw ns, epilogue ns] since the last report.
_seg: dict[str, list[int]] = {}
# Every site: [calls, rw ns, epilogue ns, frames or None, other-thread calls,
# mutation info or None, calls / rw / epilogue at the last report, logged].
# Mutation info: [epilogue calls seen (to 2), mutated inputs, then one list a
# seen call of (shape, dtype, bytes, is a view, id) a mutated input].
_sites: list[list] = []
# Mutation info of the epilogue built last, taken by the next runtime wrapper.
_last_info: list | None = None
# Label -> [calls, ns] of whole calls timed by their call sites since the last
# report (``call_done``).
_calls: dict[str, list[int]] = {}
# The step thread's CPU time at its last host phase mark (0: none yet) and the
# CPU ns by phase since the last report.
_cpu_last = [0]
_cpu: dict[str, int] = {}

_SITE = [0, 0, 0, None, 0, None, 0, 0, 0, False]

_RW_SRC = """
def _timed_rw(_compiled_fn_, _first_ctx_, _on_before_call_, args):
    if _gid() != _main[0]:
        _site[4] += 1
        return _fn(_compiled_fn_, _first_ctx_, _on_before_call_, args)
    _st = _stack
    _st.append(0)
    _t = _ns()
    try:
        return _fn(_compiled_fn_, _first_ctx_, _on_before_call_, args)
    finally:
        _d = _ns() - _t
        _m = _st.pop()
        _site[0] += 1
        _site[1] += _d
        _site[2] += _m
        _pend.append((_site, _d, _m))
        if _site[3] is None:
            _f = _getframe(1)
            _lab = []
            while _f is not None and len(_lab) < 24:
                _lab.append((_f.f_code.co_filename, _f.f_lineno, _f.f_code.co_name))
                _f = _f.f_back
            _site[3] = _lab
"""

_MUT_SRC = """
def _timed_mut(orig_inputs, updated_inputs):
    _t = _ns()
    _fn(orig_inputs, updated_inputs)
    _d = _ns() - _t
    if _stack and _gid() == _main[0]:
        _stack[-1] += _d
    if _info[0] < 2:
        _info[0] += 1
        _info.append([
            (
                tuple(orig_inputs[_i].shape),
                str(orig_inputs[_i].dtype),
                orig_inputs[_i].numel() * orig_inputs[_i].element_size(),
                orig_inputs[_i]._base is not None,
                id(orig_inputs[_i]),
            )
            for _i in _idx
        ])
"""


def _mutated_indices(source: str) -> list[int]:
    """Input indices the generated epilogue writes, in order (the first
    ``orig_inputs[k]`` of each line)."""
    out = []
    for line in source.splitlines():
        i = line.find("orig_inputs[")
        if i < 0:
            continue
        j = line.find("]", i)
        k = int(line[i + len("orig_inputs[") : j])
        if k not in out:
            out.append(k)
    return out


def install(rank: int) -> None:
    """Wraps the AOT runtime wrappers and mutation epilogues torch generates
    from here on, in this process."""
    global _installed, _orig, _rank, CALLS_ON
    if _installed:
        return
    if not envs.VLLM_TPU_HOST_PHASES:
        logger.warning(
            "VLLM_TPU_AOT_TIMING needs VLLM_TPU_HOST_PHASES=N (its report cadence); "
            "not installed"
        )
        return
    from torch._functorch._aot_autograd import subclass_codegen

    from vllm_torchtpu.runner import host_phases

    orig = subclass_codegen._compile_and_exec_source

    def patched(source, globals_dict, fn_name, artifact_name, wrapped_fn=None):
        global _last_info
        fn = orig(source, globals_dict, fn_name, artifact_name, wrapped_fn)
        if artifact_name == "mutation_epilogue":
            idx = tuple(_mutated_indices(source))
            info = [0, len(idx)]
            _last_info = info
            g = {
                "_fn": fn,
                "_ns": time.perf_counter_ns,
                "_gid": threading.get_ident,
                "_main": _main,
                "_stack": _stack,
                "_info": info,
                "_idx": idx,
            }
            return orig(_MUT_SRC, g, "_timed_mut", "aot_timing_mutation_epilogue")
        if artifact_name == "runtime_wrapper_orchestration":
            site = list(_SITE)
            site[5], _last_info = _last_info, None
            _sites.append(site)
            g = {
                "_fn": fn,
                "_ns": time.perf_counter_ns,
                "_gid": threading.get_ident,
                "_main": _main,
                "_stack": _stack,
                "_pend": _pend,
                "_site": site,
                "_getframe": sys._getframe,
            }
            return orig(_RW_SRC, g, "_timed_rw", "aot_timing_runtime_wrapper")
        return fn

    _orig = orig
    subclass_codegen._compile_and_exec_source = patched
    host_phases.set_aot(on_mark, on_step, report)
    _rank = rank
    _main[0] = threading.get_ident()
    _installed = True
    CALLS_ON = True
    logger.info("q38 AOT TIMING installed (rank %d, pid %d)", rank, os.getpid())


def call_done(label: str, start_ns: int) -> None:
    """Adds one whole call that began at ``start_ns`` (perf_counter_ns) to
    ``label``: the call site's view of a compiled module's call, dynamo and
    the module wrapper included. Calls on other threads are not counted."""
    if threading.get_ident() != _main[0]:
        return
    e = _calls.get(label)
    if e is None:
        e = _calls[label] = [0, 0]
    e[0] += 1
    e[1] += time.perf_counter_ns() - start_ns


def timed(label: str):
    """Times every call of the decorated compiled callable whole under ``label``
    (``call_done``); returns the callable itself unless VLLM_TPU_AOT_TIMING is
    set when the decorator runs (module import)."""

    def deco(fn):
        if not envs.VLLM_TPU_AOT_TIMING:
            return fn

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not CALLS_ON:
                return fn(*args, **kwargs)
            start = time.perf_counter_ns()
            try:
                return fn(*args, **kwargs)
            finally:
                call_done(label, start)

        return wrapper

    return deco


def on_step() -> None:
    ident = threading.get_ident()
    if ident != _main[0]:
        _main[0] = ident
        _cpu_last[0] = 0


def on_mark(name: str) -> None:
    """Charges the step thread's CPU time and the calls since the previous mark
    to the phase ``name``."""
    if threading.get_ident() == _main[0]:
        now = time.thread_time_ns()
        if _cpu_last[0]:
            _cpu[name] = _cpu.get(name, 0) + now - _cpu_last[0]
        _cpu_last[0] = now
    if not _pend:
        return
    s = _seg.get(name)
    if s is None:
        s = _seg[name] = [0, 0, 0]
    for _, d, m in _pend:
        s[0] += 1
        s[1] += d
        s[2] += m
    _pend.clear()


def _label(frames: list | None) -> str:
    """The compiled function and its caller: the first two frames from inside
    out in vllm_torchtpu (compilation helpers skipped), else in any file
    outside torch."""
    if not frames:
        return "?"
    own = [
        (f, n, l)
        for f, n, l in frames
        if "vllm_torchtpu/" in f and "/compilation/" not in f
    ]
    if not own:
        own = [
            (f, n, l)
            for f, n, l in frames
            if "/torch/" not in f and "/torch_tpu/" not in f and not f.startswith("<")
        ]
    if not own:
        return "?"
    return " <- ".join(f"{l}@{os.path.basename(f)}:{n}" for f, n, l in own[:2])


def _info_line(info: list | None) -> str:
    if info is None:
        return "muts=0"
    first = info[2] if len(info) > 2 else []
    second = info[3] if len(info) > 3 else None
    parts = []
    for k, (shape, dtype, nbytes, view, ident) in enumerate(first):
        same = "?" if second is None else ("same" if second[k][4] == ident else "new")
        parts.append(
            f"{list(shape)}:{dtype.replace('torch.', '')}:{nbytes}B"
            f"{':view' if view else ''}:{same}"
        )
    return f"muts={info[1]} [" + ", ".join(parts) + "]"


def report(steps: int, every: int) -> None:
    """One AOTTIME line a rank for the last ``every`` steps; rank 0 also logs
    an AOTSITE line for each call site once its epilogue ran twice (or at its
    first report without one)."""
    seg = sorted(_seg.items(), key=lambda kv: -kv[1][1])
    tot = [sum(v[i] for _, v in seg) for i in range(3)]
    by_label: dict[str, list[float]] = {}
    for s in _sites:
        dc, dr, dm = s[0] - s[6], s[1] - s[7], s[2] - s[8]
        s[6], s[7], s[8] = s[0], s[1], s[2]
        if not dc:
            continue
        lab = _label(s[3])
        e = by_label.setdefault(lab, [0, 0, 0, 0])
        e[0] += dc
        e[1] += dr
        e[2] += dm
        e[3] = max(e[3], 0 if s[5] is None else s[5][1])
        if not s[9] and _rank == 0 and (s[5] is None or s[5][0] >= 2):
            s[9] = True
            logger.info(
                "AOTSITE rank=%d site=%s other_thread_calls=%d %s",
                _rank,
                lab,
                s[4],
                _info_line(s[5]),
            )
    segs = " ".join(
        f"{k}={v[0] / every:.2f}/{v[1] / 1e3 / every:.0f}/{v[2] / 1e3 / every:.0f}"
        for k, v in seg
    )
    sites = " | ".join(
        f"{lab}={e[0] / every:.2f}/{e[1] / 1e3 / e[0]:.1f}/{e[2] / 1e3 / e[0]:.1f}/m{e[3]}"
        for lab, e in sorted(by_label.items(), key=lambda kv: -kv[1][1])
    )
    calls = " ".join(
        f"{k}={v[0] / every:.2f}/{v[1] / 1e3 / v[0]:.1f}" for k, v in _calls.items() if v[0]
    )
    logger.info(
        "AOTTIME rank=%d steps=%d per-step calls=%.2f rw_us=%.0f epilogue_us=%.0f "
        "(phase=calls/rw_us/epilogue_us a step) %s || (site=calls a step/rw_us a "
        "call/epilogue_us a call/mutated inputs) %s || (whole call=calls a step/us "
        "a call) %s",
        _rank,
        steps,
        tot[0] / every,
        tot[1] / 1e3 / every,
        tot[2] / 1e3 / every,
        segs,
        sites,
        calls or "none",
    )
    if _cpu:
        logger.info(
            "AOTCPU rank=%d steps=%d cpu_us=%.0f (phase=step thread CPU us a step) %s",
            _rank,
            steps,
            sum(_cpu.values()) / 1e3 / every,
            " ".join(
                f"{k}={v / 1e3 / every:.0f}"
                for k, v in sorted(_cpu.items(), key=lambda kv: -kv[1])
            ),
        )
    _seg.clear()
    _calls.clear()
    _cpu.clear()


def uninstall_for_test() -> None:
    """Restores torch's code generator and drops every recorded call and site
    (tests); wrappers built while installed keep timing."""
    global _installed, _orig, _last_info, CALLS_ON
    from torch._functorch._aot_autograd import subclass_codegen

    from vllm_torchtpu.runner import host_phases

    if _orig is not None:
        subclass_codegen._compile_and_exec_source = _orig
    _orig = None
    host_phases._aot = None
    _installed = False
    CALLS_ON = False
    _last_info = None
    _calls.clear()
    _cpu.clear()
    _cpu_last[0] = 0
    _stack.clear()
    _pend.clear()
    _seg.clear()
    _sites.clear()
