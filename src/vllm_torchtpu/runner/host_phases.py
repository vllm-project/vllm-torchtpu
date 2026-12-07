# SPDX-License-Identifier: Apache-2.0
"""Per-step host time of the runner's phases (VLLM_TPU_HOST_PHASES=N).

``mark(name)`` charges the host time since the previous mark to ``name``;
``begin_step()`` charges the time since the previous step's last mark to
``idle`` (engine core, IPC and scheduling between runner calls). Every N
steps each rank logs p50 / p90 / mean microseconds per phase, so the ranks'
host budgets can be compared without a profiler. ``nested(name, ns)`` records
host time a caller measured inside a phase; it is logged after the phases,
outside their total. A mark costs about a microsecond; with N=0 (the default)
every call returns at once.
"""

import time

import numpy as np

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_EVERY = envs.VLLM_TPU_HOST_PHASES
_last: int | None = None
# Called as hook(name, start_ns, end_ns) for every mark (host_admit_probe).
_hook = None
_samples: dict[str, list[int]] = {}
_nested: dict[str, list[int]] = {}
_steps = 0
_rank = -1


def set_rank(rank: int) -> None:
    global _rank
    _rank = rank


def set_hook(hook) -> None:
    global _hook
    _hook = hook


def begin_step() -> None:
    global _steps
    if not _EVERY:
        return
    if _last is not None:
        mark("idle")
    else:
        _set_last()
    _steps += 1
    if _steps % _EVERY == 0:
        _report()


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
        if _hook is not None:
            _hook(name, _last, now)
    _last = now


def nested(name: str, ns: int) -> None:
    """Records `ns` of host time spent inside the current phase as `name`."""
    if not _EVERY:
        return
    _nested.setdefault(name, []).append(int(ns))


def _stats(values: list[int]) -> str:
    v = np.asarray(values, dtype=np.float64) / 1e3
    return (
        f"{np.percentile(v, 50):.0f}/{np.percentile(v, 90):.0f}/"
        f"{float(v.sum()) / _EVERY:.0f}"
    )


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
    within = " ".join(f"{n}={_stats(v)}" for n, v in _nested.items())
    logger.info(
        "HOSTPHASES rank=%d steps=%d per-step host us (p50/p90/mean-per-step) "
        "total_mean=%.0f %s%s",
        _rank,
        _steps,
        total,
        " ".join(parts),
        f" within: {within}" if within else "",
    )
    _samples.clear()
    _nested.clear()
