# SPDX-License-Identifier: Apache-2.0
"""Sub-marks of a PD decode's Stage-3 submit pass, LANDX deferred repack and
early-poll submit-state broadcast (q38 B1L1 S3-MARKS; VLLM_TPU_S3_MARKS=1,
default off).

Log only and host only; needs ``VLLM_TPU_HOST_PHASES``:

- Extra ``host_phases`` marks. Inside ``kv_load_submit``: ``s3_pre`` (the
  pass up to the batched admission's collective), ``s3_adm_wait`` and
  ``s3_adm_hook`` (that collective's wall outside and inside the KVL-INWAIT
  plan units run while it is in flight), ``s3_local`` (per load reaching the
  all-staged check: bind, reserve, task staging and the previous load's
  dispatch), ``s3_staged_ar`` (the all-staged all-reduce), ``s3_post`` (the
  pass's tail), ``rp_plan`` (a repack up to its run: the inline plan when the
  load has no in-wait plan), ``rp_run`` (the repack's run: index uploads and
  program dispatch) and ``rp_verify`` (its landing verify). Inside
  ``kv_poll_early``: ``poll_pre`` and ``poll_sync`` (the TP submit-state
  broadcast). An old phase equals the sum of its new sub-phases plus its
  remainder.
- Per-step classes, a bit OR: 1 the pass had a candidate, 2 the LANDX
  deferred repack ran, 4 the broadcast ran, 8 the previous step had 1 or 2.
  Every ``STATS_EVERY`` worker steps each rank logs one ``q38 S3MARKS`` line
  per non-empty class: p50 / p90 / mean microseconds per step of the step's
  wall (``total``) and of every host phase, over that class's steps (a phase
  absent from a step counts 0).
- Admission overruns: a plan unit after which the admission loop's own
  ``work.is_completed()`` returned True (``stage3_admission.prepare`` then
  leaves the loop without calling the hook again). ``adm_overrun_us_ub`` sums
  those units' durations: an upper bound of their time past the collective's
  completion, which a synchronous unit cannot observe.

The per-step record rides ``host_phases``' mark hook (one slot, which
VLLM_TPU_HOSTADMIT_PROBE also takes, so the two are refused together) and
closes at the ``idle`` mark of the next ``begin_step``. With the key unset
every call site skips at ``if s3_marks.ON`` and nothing is installed: no mark,
no hook, no line. No device program, collective, scheduler decision or op
changes with the key: the marks read the clock and append to host lists.

Lines, plain per-rank logging: ``q38 S3MARKS engaged=1 ...`` at a worker's
first closed step, and the class lines every ``STATS_EVERY`` steps.
"""

import os
import time

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import host_phases

logger = init_logger(__name__)

ENABLED = bool(envs.VLLM_TPU_S3_MARKS)
STATS_EVERY = 2000
CAND, REPACK, SYNC, AFTER = 1, 2, 4, 8
# Set to "real" by pd_staging when it binds this module (its path-load
# fallback leaves the repack marks off and this value "absent").
PD_STAGING = "absent"


def refusals() -> list[str]:
    """Why the key cannot run in this process (empty: it can)."""
    why = []
    if not envs.VLLM_TPU_HOST_PHASES:
        why.append("needs VLLM_TPU_HOST_PHASES > 0 (the sub-marks are host_phases marks)")
    if envs.VLLM_TPU_HOSTADMIT_PROBE:
        why.append("VLLM_TPU_HOSTADMIT_PROBE takes the same host_phases mark hook")
    return why


if ENABLED and refusals():
    raise ValueError("VLLM_TPU_S3_MARKS is refused: " + "; ".join(refusals()))
ON = ENABLED


class _State:
    def __init__(self) -> None:
        self.cur: dict[str, int] = {}
        self.flags = 0
        self.prev_land = False
        # cand, adm, rp, chunks, adm_units, adm_overrun, adm_overrun_ns
        self.counts = [0] * 7
        # Duration of the last admission hook call that ran a unit, until the
        # next call (None: no such unit pending).
        self.unit_ns = None
        self.steps = 0
        self.engaged = False
        # cls -> {"n": steps, "cnt": counts, "total": [ns], "ph": {name: [ns]}}
        self.win: dict[int, dict] = {}


_S = _State()


def _on_mark(name: str, start_ns: int, end_ns: int) -> None:
    """host_phases' hook: every mark of this worker, in order."""
    cur = _S.cur
    cur[name] = cur.get(name, 0) + (end_ns - start_ns)
    if name == "idle":
        _close()


def _close() -> None:
    """``begin_step``'s idle mark ends a step: file its record by class."""
    s = _S
    cls = s.flags | (AFTER if s.prev_land else 0)
    s.prev_land = bool(s.flags & (CAND | REPACK))
    w = s.win.get(cls)
    if w is None:
        w = s.win[cls] = {"n": 0, "cnt": [0] * 7, "total": [], "ph": {}}
    total = 0
    ph = w["ph"]
    for name, ns in s.cur.items():
        total += ns
        vals = ph.get(name)
        if vals is None:
            vals = ph[name] = []
        vals.append(ns)
    w["total"].append(total)
    w["n"] += 1
    cnt = w["cnt"]
    for i, v in enumerate(s.counts):
        cnt[i] += v
    s.cur = {}
    s.flags = 0
    s.counts = [0] * 7
    s.steps += 1
    if not s.engaged:
        engaged_line()
    if s.steps % STATS_EVERY == 0:
        report()


def _fmt(vals, n: int) -> str:
    v = np.zeros(n, dtype=np.float64)
    v[: len(vals)] = vals
    v /= 1e3
    return "%.0f/%.0f/%.0f" % (np.percentile(v, 50), np.percentile(v, 90), v.sum() / n)


def engaged_line() -> str:
    _S.engaged = True
    line = (
        "q38 S3MARKS engaged=1 rank=%d pid=%d every=%d host_phases=%d pd_staging=%s "
        "hd_marks=%d kvl_inwait=%d batched_admission=%d fast_admit=%d landx=%d "
        "defer_submit=%d early_poll=%d"
        % (
            host_phases._rank,
            os.getpid(),
            STATS_EVERY,
            int(envs.VLLM_TPU_HOST_PHASES),
            PD_STAGING,
            int(bool(envs.VLLM_TPU_HD_MARKS)),
            int(bool(envs.VLLM_TPU_KVL_INWAIT)),
            int(bool(envs.QWEN4_EXP_PD_BATCHED_ADMISSION)),
            int(bool(envs.QWEN4_EXP_PD_FAST_ADMIT)),
            int(bool(envs.QWEN4_EXP_PD_LANDX_DEFER_REPACK)),
            int(bool(envs.QWEN4_EXP_PD_DEFER_LOAD_SUBMIT)),
            int(bool(envs.QWEN4_EXP_PD_EARLY_POLL)),
        )
    )
    logger.info("%s", line)
    return line


def report() -> list[str]:
    """One line per non-empty class of the steps since the last report."""
    lines = []
    for cls in sorted(_S.win):
        w = _S.win[cls]
        n = w["n"]
        c = w["cnt"]
        parts = ["total=" + _fmt(w["total"], n)]
        parts += ["%s=%s" % (name, _fmt(vals, n)) for name, vals in w["ph"].items()]
        line = (
            "q38 S3MARKS rank=%d steps=%d cls=%d n=%d cand=%d adm=%d rp=%d chunks=%d "
            "adm_units=%d adm_overrun=%d adm_overrun_us_ub=%.0f per-step host us "
            "(p50/p90/mean) %s"
            % (host_phases._rank, _S.steps, cls, n, c[0], c[1], c[2], c[3], c[4], c[5],
               c[6] / 1e3, " ".join(parts))
        )
        logger.info("%s", line)
        lines.append(line)
    _S.win = {}
    return lines


# --- call sites (each behind ``if s3_marks.ON``) ------------------------------


def mark(name: str) -> None:
    host_phases.mark(name)


def note_pass(candidates: int) -> None:
    """The batched admission's candidates (the pass reaches its collective)."""
    if candidates:
        _S.flags |= CAND
        _S.counts[0] += candidates


def note_admit() -> None:
    """A load passed the all-staged check (its submit is dispatched next)."""
    _S.counts[1] += 1


def note_repack(names: int) -> None:
    """The LANDX deferred repack of this step's named loads."""
    if names:
        _S.flags |= REPACK
        _S.counts[2] += names


def note_chunks(chunks: int) -> None:
    """One repack run's programs (``run_repack``)."""
    _S.counts[3] += chunks


def note_sync() -> None:
    """The early poll's TP submit-state broadcast ran."""
    _S.flags |= SYNC


def wrap_admission_hook(hook):
    """``stage3_admission.prepare``'s wait hook with ``s3_adm_wait`` marked
    before each call and ``s3_adm_hook`` after it; None stays None. Every call
    is seen, including those that run no unit (they return False)."""
    if hook is None:
        return None

    def marked() -> bool:
        s = _S
        # Called again: the loop's is_completed() after the previous unit was False.
        s.unit_ns = None
        host_phases.mark("s3_adm_wait")
        t0 = time.perf_counter_ns()
        more = hook()
        host_phases.mark("s3_adm_hook")
        if more:
            s.counts[4] += 1
            s.unit_ns = time.perf_counter_ns() - t0
        return more

    return marked


def admission_done() -> None:
    """After ``stage3_admission.prepare`` returned. The loop is ``while not
    work.is_completed() and wait_hook()``: a last call that ran a unit was
    followed by an is_completed() that returned True, so that unit ended after
    the collective had completed (an overrun)."""
    s = _S
    if s.unit_ns is not None:
        s.counts[5] += 1
        s.counts[6] += s.unit_ns
        s.unit_ns = None


if ON:
    host_phases.set_hook(_on_mark)
