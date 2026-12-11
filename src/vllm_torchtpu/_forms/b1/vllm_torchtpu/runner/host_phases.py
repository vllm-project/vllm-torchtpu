# SPDX-License-Identifier: Apache-2.0
"""Per-step host time of the runner's phases (VLLM_TPU_HOST_PHASES=N).

``mark(name)`` charges the host time since the previous mark to ``name``;
``begin_step()`` charges the time since the previous step's last mark to
``idle`` (engine core, IPC and scheduling between runner calls). Every N
steps each rank logs p50 / p90 / mean microseconds per phase, so the ranks'
host budgets can be compared without a profiler. A mark costs about a
microsecond; with N=0 (the default) every call returns at once.
"""

import time

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_EVERY = envs.VLLM_TPU_HOST_PHASES
_last: int | None = None
# Called as hook(name, start_ns, end_ns) for every mark (host_admit_probe).
_hook = None
_samples: dict[str, list[int]] = {}
# This step's phases so far and the last step's, ns by phase (``step_phases``).
_cur: dict[str, int] = {}
_prev: dict[str, int] = {}
_steps = 0
_rank = -1
# (on_mark(name), on_step(), report(steps, every)) of runner/aot_timing.py
# under VLLM_TPU_AOT_TIMING, else None.
_aot = None


def set_rank(rank: int) -> None:
    global _rank
    _rank = rank


def set_hook(hook) -> None:
    global _hook
    _hook = hook


def set_aot(on_mark, on_step, report) -> None:
    global _aot
    _aot = (on_mark, on_step, report)


def span(name: str, start_ns: int, end_ns: int) -> None:
    """Hands a span timed by the caller, on any thread, to the hook only (no
    per-step sample)."""
    hook = _hook
    if hook is not None:
        hook(name, start_ns, end_ns)


def begin_step() -> None:
    global _steps, _cur, _prev
    if not _EVERY:
        return
    _prev, _cur = _cur, {}
    if _last is not None:
        mark("idle")
    else:
        _set_last()
    _steps += 1
    if _aot is not None:
        _aot[1]()
    if _steps % _EVERY == 0:
        _report()
        if _aot is not None:
            _aot[2](_steps, _EVERY)


def _set_last() -> None:
    global _last
    _last = time.perf_counter_ns()


def mark(name: str) -> None:
    global _last
    if not _EVERY:
        return
    now = time.perf_counter_ns()
    if _last is not None:
        _samples.setdefault(name, []).append(now - _last)
        _cur[name] = _cur.get(name, 0) + now - _last
        if _hook is not None:
            _hook(name, _last, now)
        if _aot is not None:
            _aot[0](name)
    _last = now


def step_phases() -> tuple[dict[str, int], dict[str, int]] | None:
    """(this step's phases so far, the last step's), microseconds by phase,
    as the HOSTPHASES report sums them; None with the phases off."""
    if not _EVERY:
        return None

    def us(d):
        return {k: round(v / 1e3) for k, v in d.items()}

    return us(_cur), us(_prev)


def _report() -> None:
    parts = []
    total = 0.0
    for name, values in _samples.items():
        v = np.asarray(values, dtype=np.float64) / 1e3
        mean = float(v.sum()) / _EVERY
        total += mean
        parts.append(
            f"{name}={np.percentile(v, 50):.0f}/{np.percentile(v, 90):.0f}/{mean:.0f}"
        )
    logger.info(
        "HOSTPHASES rank=%d steps=%d per-step host us (p50/p90/mean-per-step) "
        "total_mean=%.0f %s",
        _rank,
        _steps,
        total,
        " ".join(parts),
    )
    _samples.clear()
