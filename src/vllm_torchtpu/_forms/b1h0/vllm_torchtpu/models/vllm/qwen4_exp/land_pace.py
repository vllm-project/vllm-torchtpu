# SPDX-License-Identifier: Apache-2.0
"""A landing budget per decode step, engine core (q38 SVGAP-3 LAND-PACE).

On a staged PD consumer with LAND-OVERLAP (QWEN4_EXP_PD_LANDX_DEFER_REPACK) the
scheduler holds every load that landed on all ranks out of vLLM's
finished_recving and names ALL of them in the next build_connector_meta
(``qwen_landx_repack_req_ids``); every rank repacks the named loads after that
step's forward and the scheduler releases them one step later. Nothing caps how
many loads one step names: on the B1 served form a landing step names 1.61 loads
on average, with a tail (measured, arm A W_STEADY rank 0), and that step's repack
host work (plan + run, about 1.66 ms per load on rank 0) overruns the
previous-results wait it is meant to hide in.

``VLLM_TPU_LAND_PACE=<budget_tokens>[:<max_hold_steps>]`` (default off): each
build names the held loads OLDEST FIRST while the sum of their landed tokens
(``update_state_after_alloc``'s ``num_external_tokens``) stays within
``budget_tokens``; the oldest held load is always named, and a load already
carried ``max_hold_steps`` builds (default 4) is named whatever the budget.
A load that is not named stays held (out of finished_recving, staging kept) and is
carried, oldest first, into the next build. A carried load whose request has
finished meanwhile is named at once, so the aborted-while-landing guard drops it
and LAND-OVERLAP releases it exactly as today. ``1:4`` names one load per step.

What is the same as without the key (C): every load is repacked by the same
programs from the same staging rows into the same pool rows; the worker obeys
the names it receives as before. What differs: the step in which a held load is
named (at most ``max_hold_steps`` later) and so the step its request is first
scheduled; its staging pages stay reserved for those steps.

Lines (engine core and every worker process build the connector; only the
scheduler's instance names loads): ``q38 LAND_PACE engaged=...`` once per
connector, and ``q38 LAND_PACE sched ...`` at the first named load and then every
``STATS_EVERY`` named loads.
"""

import os

try:
    from vllm_torchtpu.logger import init_logger

    logger = init_logger(__name__)
except ImportError:  # loaded by path without the package
    import logging

    logger = logging.getLogger(__name__)

KEY = "VLLM_TPU_LAND_PACE"
DEFAULT_MAX_HOLD = 4
STATS_EVERY = 100  # named held loads between 'q38 LAND_PACE sched' lines
_PRUNE_AT = 4096  # recorded token counts before stale entries are pruned

ENGAGED = "q38 LAND_PACE engaged=%d pid=%d role=%s key=%r budget_tokens=%d max_hold=%d reason=%s"
SCHED = (
    "q38 LAND_PACE sched builds=%d named=%d paced=%d forced=%d finished=%d "
    "carry_builds=%d carried_now=%d carried_max=%d tokens_named=%d"
)


def parse(raw) -> tuple[int, int] | None:
    """``(budget_tokens, max_hold_steps)``, or None when off (unset, empty or
    ``"0"``). Anything else that is not ``B`` or ``B:H`` with integers B >= 1,
    H >= 0 raises: a misspelled key must not run as a silent no-op."""
    text = "" if raw is None else str(raw).strip()
    if text in ("", "0"):
        return None
    parts = text.split(":")
    try:
        if len(parts) > 2:
            raise ValueError(text)
        budget = int(parts[0])
        hold = int(parts[1]) if len(parts) == 2 else DEFAULT_MAX_HOLD
    except ValueError:
        raise ValueError(
            f"{KEY} must be '<budget_tokens>[:<max_hold_steps>]' (integers), got {raw!r}"
        ) from None
    if budget < 1 or hold < 0:
        raise ValueError(f"{KEY} needs budget_tokens >= 1 and max_hold_steps >= 0, got {raw!r}")
    return budget, hold


def key_value() -> str:
    """The raw key (envs; read directly when loaded by path)."""
    try:
        from vllm_torchtpu import envs

        return str(envs.VLLM_TPU_LAND_PACE or "")
    except ImportError:
        return os.environ.get(KEY, "")


class LandPace:
    """The scheduler-side pacing state of one connector."""

    def __init__(self, budget: int, max_hold: int):
        self.budget = int(budget)
        self.max_hold = int(max_hold)
        # req id -> landed tokens (num_external_tokens at allocation)
        self.tokens: dict[str, int] = {}
        # req id -> builds this held load has been carried so far
        self.age: dict[str, int] = {}
        self.counts = dict(
            builds=0, named=0, paced=0, forced=0, finished=0, carry_builds=0,
            carried_max=0, tokens_named=0,
        )
        self.last_carried = 0

    def note_alloc(self, req_id: str, num_external_tokens: int) -> None:
        """``update_state_after_alloc``: the tokens this load will land."""
        self.tokens[req_id] = int(num_external_tokens)
        if len(self.tokens) > _PRUNE_AT:
            keep = set(self.age)
            for r in [r for r in self.tokens if r not in keep][: len(self.tokens) // 2]:
                # The oldest half of the records of loads that are not carried:
                # a load lands within seconds, so these belong to loads that
                # failed or were aborted before landing.
                self.tokens.pop(r, None)

    def split(self, names, held, loads) -> tuple[list[str], list[str]]:
        """``build_connector_meta``: ``(named, carried)`` from this build's
        landed loads ``names`` (carried loads first, oldest first, then this
        step's landings). Only held LAND-OVERLAP loads are paced; any other
        name passes through. ``loads``: req id -> request (the guard's records)."""
        c = self.counts
        c["builds"] += 1
        before = c["named"]
        named: list[str] = []
        carried: list[str] = []
        used = 0
        budgeted = 0
        # Strict age order: once a held load is carried, no younger one overtakes it
        # within the budget (only the max-hold force, which an older load meets first).
        stop = False
        for r in names:
            if r not in held:
                named.append(r)
                continue
            request = loads.get(r)
            if request is not None and request.is_finished():
                # Finished while held: name it now; the guard drops it and
                # LAND-OVERLAP releases it (blocks freed), as today.
                named.append(r)
                c["finished"] += 1
                self._forget(r)
                continue
            tok = self.tokens.get(r, self.budget)
            age = self.age.get(r, 0)
            fits = not stop and (budgeted == 0 or used + tok <= self.budget)
            if fits or age >= self.max_hold:
                if not fits:
                    c["forced"] += 1
                named.append(r)
                used += tok
                budgeted += 1
                c["named"] += 1
                c["tokens_named"] += tok
                self._forget(r)
                continue
            stop = True
            carried.append(r)
            self.age[r] = age + 1
            c["paced"] += 1
        if carried:
            c["carry_builds"] += 1
            c["carried_max"] = max(c["carried_max"], len(carried))
        self.last_carried = len(carried)
        if c["named"] > before and (before == 0 or before // STATS_EVERY != c["named"] // STATS_EVERY):
            # The first named load, then every STATS_EVERY named loads.
            logger.info("%s", self.stats_line())
        return named, carried

    def _forget(self, r: str) -> None:
        self.tokens.pop(r, None)
        self.age.pop(r, None)

    def stats_line(self, carried_now: int | None = None) -> str:
        c = self.counts
        return SCHED % (
            c["builds"], c["named"], c["paced"], c["forced"], c["finished"],
            c["carry_builds"], self.last_carried if carried_now is None else carried_now,
            c["carried_max"], c["tokens_named"],
        )


def build(landx: bool, producer: bool, role) -> LandPace | None:
    """Connector build: the pacing state, or None (key off, or a producer).
    The key on a consumer without LAND-OVERLAP is refused, never a silent no-op."""
    raw = key_value()
    parsed = parse(raw)
    if parsed is None:
        return None
    role_name = str(getattr(role, "name", role)).lower()
    budget, hold = parsed
    if producer:
        logger.info(ENGAGED, 0, os.getpid(), role_name, raw, budget, hold, "producer")
        return None
    if not landx:
        raise ValueError(
            f"{KEY} is refused: needs QWEN4_EXP_PD_LANDX_DEFER_REPACK=1 on a staged consumer"
        )
    logger.info(ENGAGED, 1, os.getpid(), role_name, raw, budget, hold, "-")
    return LandPace(budget, hold)
