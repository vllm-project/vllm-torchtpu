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
"""q38 L6-HOST: step-time switches and in-process A/B windows for host levers.

Every L6 host lever is read here once per worker step, never at trace time,
so turning a lever on or off changes no compiled program and an arm that sets
it reuses the compile cache of the arm that does not.

Lever flags (one env var per lever, see ``LEVERS``):

* unset, ``""`` or ``"0"``: off;
* ``"1"``: on for every step;
* ``"ab:<c>[,<c>...]"``: on only in windows whose class is one of the listed
  classes (needs ``VLLM_TPU_L6_AB_PERIOD_MS`` or ``VLLM_TPU_L6_AB_STEPS``).

Windows: ``k = time_ns // (VLLM_TPU_L6_AB_PERIOD_MS ms)``, class
``k mod VLLM_TPU_L6_AB_CLASSES`` (default 2). Or, with
``VLLM_TPU_L6_AB_STEPS=S`` (exclusive with the period), by step count:
``k = j // S`` for the process's j-th step (j counts from 1). With a period
that divides a day into a multiple of the class count (for example 20000 ms and
2 or 4 classes), the class is fixed by the time of day, so every rank and the
engine core agree on it without communicating.

Lockstep (step windows with more than one rank): a rank whose step count
drifted would read the wrong class. At step ``k*S - D``
(``D = VLLM_TPU_L6_AB_CONFIRM``) each rank writes a fingerprint of that step's
SchedulerOutput (identical on every rank at the same step) to
``<dir>/w<k>_r<rank>`` (``dir = VLLM_TPU_L6_AB_DIR`` or
``/dev/shm/q38_l6ab_<ppid>``). At step ``k*S - 1`` each rank reads all entries
of window k; window k runs its classes only if every entry exists and all are
equal. Otherwise every ``ab:`` lever is off for the rest of the run (uniform
``1`` levers are unaffected) and the rank logs one ERROR. Window 0 is never
confirmed and runs with ``ab:`` levers off.

Each process logs one line per window when the next window starts (and, with
no windows, one line every 20 s):

``q38 L6AB role=<r> window=<k> class=<c> steps=<n> on=<lever+lever|->
counts=<lever.key=n,...|->`` (one line).

``VLLM_TPU_L6_CHECK_STEPS=N`` bounds every lever's CHECK mode to the process's
first N worker steps (``check_allowed``).
"""

from __future__ import annotations

import hashlib
import os
import time
from collections.abc import Callable
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# Lever name -> env var. A lever joins here, in envs.py and in the compile-key
# ignore list (compilation/tpu_compiler.py) at the same time.
LEVERS: dict[str, str] = {
    # core/l6_envcache.py: memoise plugin vllm_torchtpu.envs lookups per worker step.
    "envcache": "VLLM_TPU_L6_ENVS_CACHE",
    # runner/l6_steady.py: steady-step fast path (attention metadata reuse,
    # cached reorder / chunk count, upstream reorder no-op skip, adapter tables).
    "steady": "VLLM_TPU_L6_STEADY_STEP",
    # runner/decode_carry.py: steady-state decode carry for async spec decode.
    "carry": "VLLM_TPU_L6_DECODE_CARRY",
    # runner/l6_carry_lean.py: CARRY's host check / record from STEADY's verdict.
    "clean": "VLLM_TPU_L6_CARRY_LEAN",
    # runner/l6_prep_short.py: the carried steady step's short _prepare_inputs.
    "pshort": "VLLM_TPU_L6_PREP_SHORT",
    # runner/l6_fskip.py: no input-staging fence on a carried chunk without uploads.
    "fskip": "VLLM_TPU_L6_FENCE_SKIP",
    # runner/tpu_runner_async_output.py: convert token rows to lists once.
    "toklists": "VLLM_TPU_L6_TOKEN_LISTS",
    # runner/adapt_carry.py: merged post-forward/carry + adapter step inputs.
    "adcarry": "VLLM_TPU_L6_ADAPT_CARRY",
    # core/l6_engine_alloc.py: quiet decode calls skip the engine core's KV walk.
    "engalloc": "VLLM_TPU_L6_ENGINE_ALLOC_FAST",
    # runner/l6_ptrims.py: host-only input-prep trims (_prepare_inputs).
    "ptrims": "VLLM_TPU_L6_PREP_TRIMS",
    # runner/l6_setupfree.py: ping-pong AttentionMetadata sets on STEADY's fast path.
    "setupfree": "VLLM_TPU_L6_SETUP_FREE",
    # runner/l6_mk.py: whole-step driver context/eligibility trim and thin dispatch.
    "mkctx": "VLLM_TPU_L6_MK_CTX",
    "mkthin": "VLLM_TPU_L6_MK_THIN_TT",
    # compilation/l6_aotskip.py: per-window AOT guard-check toggle.
    "aotskip": "VLLM_TPU_L6_AOT_SKIP",
}

_UNIFORM_LOG_MS = 20000


def _parse(name: str, raw: str, classes: int) -> tuple[bool, frozenset[int] | None]:
    """(uniform_on, window classes or None) for one lever flag value."""
    raw = (raw or "").strip().lower()
    if raw in ("", "0", "false", "off"):
        return False, None
    if raw in ("1", "true", "on"):
        return True, None
    if raw.startswith("ab:"):
        cls = frozenset(
            int(x) for x in raw[3:].replace("+", ",").split(",") if x.strip()
        )
        if not cls or any(c < 0 or c >= classes for c in cls):
            raise ValueError(f"{name}={raw!r}: classes must lie in [0, {classes})")
        return False, cls
    raise ValueError(f"{name}={raw!r}: expected 0, 1 or ab:<c>[,<c>...]")


# Module state, (re)built by _resolve(); tests set os.environ and call it.
PERIOD_MS = 0
STEPS = 0
CLASSES = 2
CONFIRM = 16
CHECK_STEPS = 0
WINDOWED = False
ACTIVE = False
_cfg: dict[str, tuple[bool, frozenset[int] | None]] = {}
_state: dict[str, Any] = {}
_states: dict[str, dict[str, Any]] = {"worker": _state}
_ENGINE_CORE_LEVERS = frozenset({"engalloc"})


def _empty_state(role: str) -> dict[str, Any]:
    return {
        "win": None,
        "cls": None,
        "steps": 0,
        "counts": {},
        "on": {},
        "role": role,
        "j": 0,
        "confirmed": None,
        "sync_off": False,
        "rank_world": None,
        "store": None,
        "check_closed": False,
        "seq": 0,
    }


def _role_state(role: str) -> dict[str, Any]:
    st = _states.get(role)
    if st is None:
        st = _empty_state(role)
        _states[role] = st
    return st


def _state_for_lever(lever: str, role: str | None = None) -> dict[str, Any]:
    if role is not None:
        return _role_state(role)
    if lever in _ENGINE_CORE_LEVERS:
        ec = _states.get("engine_core")
        if ec is not None and ec["win"] is not None:
            return ec
    return _state


def _resolve() -> None:
    global PERIOD_MS, STEPS, CLASSES, CONFIRM, CHECK_STEPS, WINDOWED, ACTIVE
    PERIOD_MS = envs.VLLM_TPU_L6_AB_PERIOD_MS
    STEPS = envs.VLLM_TPU_L6_AB_STEPS
    if PERIOD_MS and STEPS:
        raise ValueError(
            "set one of VLLM_TPU_L6_AB_PERIOD_MS and VLLM_TPU_L6_AB_STEPS, not both"
        )
    CLASSES = envs.VLLM_TPU_L6_AB_CLASSES
    if CLASSES < 2:
        raise ValueError("VLLM_TPU_L6_AB_CLASSES must be >= 2")
    _cfg.clear()
    for lever, env in LEVERS.items():
        _cfg[lever] = _parse(env, getattr(envs, env), CLASSES)
    WINDOWED = any(c is not None for _, c in _cfg.values())
    CONFIRM = envs.VLLM_TPU_L6_AB_CONFIRM
    CHECK_STEPS = envs.VLLM_TPU_L6_CHECK_STEPS
    if STEPS and not 1 <= CONFIRM < STEPS:
        raise ValueError(
            "VLLM_TPU_L6_AB_CONFIRM must satisfy 1 <= D < VLLM_TPU_L6_AB_STEPS"
        )
    if WINDOWED and PERIOD_MS == 0 and STEPS == 0:
        raise ValueError(
            "an L6 lever uses ab:<classes> but neither VLLM_TPU_L6_AB_PERIOD_MS "
            "nor VLLM_TPU_L6_AB_STEPS is set"
        )
    ACTIVE = any(u or c is not None for u, c in _cfg.values())
    _state.clear()
    _state.update(_empty_state("worker"))
    _states.clear()
    _states["worker"] = _state


def check_allowed(role: str = "worker") -> bool:
    """Whether an L6 lever's CHECK mode may run on this step.

    VLLM_TPU_L6_CHECK_STEPS=N (> 0) bounds every CHECK mode to the process's
    first N steps for ``role``, so a server can verify its levers during warm-up
    and early serving and time them afterwards; 0 leaves each lever's CHECK
    setting unbounded. One INFO line when the window closes.
    """
    st = _role_state(role)
    if role != "worker" and st["win"] is None:
        st = _state
    if CHECK_STEPS <= 0 or st["j"] <= CHECK_STEPS:
        return True
    if not st["check_closed"]:
        st["check_closed"] = True
        logger.info(
            "q38 L6 CHECK window closed after %d %s steps (VLLM_TPU_L6_CHECK_STEPS)",
            CHECK_STEPS,
            role,
        )
    return False


def _rank_world() -> tuple[int, int]:
    """This worker's rank and the number of ranks that step together."""
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
    except Exception:  # noqa: BLE001 - no torch / no group: single rank
        return 0, 1
    return 0, 1


def sched_fingerprint(scheduler_output: Any) -> str:
    """A step's SchedulerOutput, identical on every TP rank at the same step:
    the scheduled request ids in order with their token counts, and the total."""
    try:
        items = list(scheduler_output.num_scheduled_tokens.items())
        raw = repr((items, int(scheduler_output.total_num_scheduled_tokens))).encode()
    except Exception as exc:  # noqa: BLE001 - a missing output is a fingerprint too
        raw = repr(("no-output", type(exc).__name__)).encode()
    return hashlib.sha1(raw).hexdigest()[:16]


def _store(st: dict[str, Any]) -> str:
    if st["store"] is None:
        st["store"] = envs.VLLM_TPU_L6_AB_DIR or f"/dev/shm/q38_l6ab_{os.getppid()}"
    return st["store"]


def _sync_disable(st: dict[str, Any], why: str) -> None:
    st["sync_off"] = True
    logger.error(
        "q38 L6AB rank %d DISABLED (every ab: L6 lever off for the rest of the "
        "run): %s",
        st["rank_world"][0],
        why,
    )


def _lockstep(
    st: dict[str, Any], j: int, fp_fn: Callable[[], str] | None
) -> None:
    """Write this rank's fingerprint for window k at step k*S - D; confirm
    window k at step k*S - 1."""
    rank, world = st["rank_world"]
    if (j + CONFIRM) % STEPS == 0:
        k = (j + CONFIRM) // STEPS
        fp = fp_fn() if fp_fn is not None else "no-fingerprint"
        path = os.path.join(_store(st), f"w{k}_r{rank}")
        try:
            os.makedirs(_store(st), exist_ok=True)
            with open(path + ".tmp", "w") as f:
                f.write(fp)
            os.replace(path + ".tmp", path)
        except OSError as exc:
            _sync_disable(st, f"cannot write {path}: {exc}")
    if (j + 1) % STEPS == 0 and not st["sync_off"]:
        k = (j + 1) // STEPS
        seen: dict[int, str | None] = {}
        for r in range(world):
            try:
                with open(os.path.join(_store(st), f"w{k}_r{r}")) as f:
                    seen[r] = f.read()
            except OSError:
                seen[r] = None
        if any(v is None for v in seen.values()) or len(set(seen.values())) != 1:
            _sync_disable(
                st,
                f"window {k}: rank fingerprints {seen} (missing or unequal: ranks "
                "out of step)",
            )
        else:
            st["confirmed"] = k


_resolve()


def _window(st: dict[str, Any], now_ns: int) -> tuple[int, str]:
    if STEPS > 0:
        k = st["j"] // STEPS
        return k, str(k % CLASSES)
    if PERIOD_MS > 0:
        k = now_ns // (PERIOD_MS * 1_000_000)
        return k, str(k % CLASSES)
    return now_ns // (_UNIFORM_LOG_MS * 1_000_000), "uniform"


def _lever_on(st: dict[str, Any], lever: str, cls: str, k: int) -> bool:
    uniform, classes = _cfg[lever]
    if uniform:
        return True
    if classes is None or cls == "uniform":
        return False
    if (
        STEPS > 0
        and st["rank_world"][1] > 1
        and (st["sync_off"] or st["confirmed"] != k)
    ):
        return False
    return int(cls) in classes


def _log_window(st: dict[str, Any]) -> None:
    on = "+".join(sorted(k for k, v in st["on"].items() if v)) or "-"
    counts = ",".join(f"{k}={v}" for k, v in sorted(st["counts"].items())) or "-"
    logger.info(
        "q38 L6AB role=%s window=%d class=%s steps=%d on=%s counts=%s",
        st["role"],
        st["win"],
        st["cls"],
        st["steps"],
        on,
        counts,
    )


def begin_step(role: str = "worker", fp_fn: Callable[[], str] | None = None) -> None:
    """Roll the window and fix every lever's state for this step.

    Call once per step before any lever is read; `fp_fn` returns this step's
    batch fingerprint (called only on the lockstep write steps). No-op beyond
    one branch when no L6 lever is set.
    """
    if not ACTIVE:
        return
    st = _role_state(role)
    if st["rank_world"] is None:
        st["rank_world"] = _rank_world() if (STEPS > 0 and WINDOWED) else (0, 1)
    st["j"] += 1
    if (
        STEPS > 0
        and WINDOWED
        and st["rank_world"][1] > 1
        and not st["sync_off"]
    ):
        _lockstep(st, st["j"], fp_fn)
    k, cls = _window(st, time.time_ns())
    if st["win"] is None:
        st["win"], st["cls"], st["role"] = k, cls, role
    elif k != st["win"]:
        _log_window(st)
        st["win"], st["cls"], st["steps"], st["counts"] = k, cls, 0, {}
    if st["steps"] == 0 or not st["on"] or st["sync_off"]:
        st["on"] = {lever: _lever_on(st, lever, cls, k) for lever in _cfg}
    st["steps"] += 1
    st["seq"] += 1


def configured(lever: str) -> bool:
    """Whether `lever`'s flag is set to 1 or ab:<classes>."""
    uniform, classes = _cfg.get(lever, (False, None))
    return uniform or classes is not None


def on(lever: str, role: str | None = None) -> bool:
    """Whether `lever` is on for the current step (False before the first
    begin_step)."""
    return bool(_state_for_lever(lever, role)["on"].get(lever, False))


def note(lever: str, key: str, n: int = 1, role: str | None = None) -> None:
    """Count an engagement event for the current window's log line."""
    if not ACTIVE:
        return
    st = _state_for_lever(lever, role)
    name = f"{lever}.{key}"
    st["counts"][name] = st["counts"].get(name, 0) + n


def current_class(role: str = "worker") -> str | None:
    return _role_state(role)["cls"]


def step_seq(role: str = "worker") -> int:
    """Steps begun since the switches were resolved (never reset by a window
    change; 0 before the first begin_step or with no lever set). A lever that
    keeps state across steps uses it to tell the next step from a later one."""
    return _role_state(role)["seq"]
