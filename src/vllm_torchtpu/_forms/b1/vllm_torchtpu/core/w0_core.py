# SPDX-License-Identifier: Apache-2.0
"""Decides which steps W0 serves and fails a faulted step's requests (engine core).

The serve-mode engine of design w0servedesign2 (Flash Rulings 211, 215) on the
engine-core side, inert unless ``VLLM_TPU_W0`` names serve:

* S1, the decision: a post-wrapper on ``Scheduler.schedule`` stamps
  ``scheduler_output.w0`` with None or ``("serve" | "shadow", seq)`` from the
  scheduler output's own fields: a live count inside one program's range
  (``programs_of``: ``VLLM_TPU_W0_MIN_LIVE`` (33 unset) to 64 requests for
  the one 64-slot program; with smaller programs set
  (``VLLM_TPU_W0_PROGRAM_<slots>`` for 8, 16, 32) or a larger one
  (``VLLM_TPU_W0_PROGRAM_128``), each live count goes to the smallest program
  that holds it, the smallest from its ``VLLM_TPU_W0_MIN_LIVE_<slots>`` and
  the 128-slot one from 65), each request 4 rows with 3 drafts,
  every context (the output's ``num_computed_tokens``, taken before
  ``_update_after_schedule`` counted the step) above 0 and within that
  program's capacity (Compare's permutation-invariant ``qsa_fill.capacity``
  over the constants of each program rank 0's first report carries; a step
  its program refuses is stock's, never another program's), no encoder input,
  W0 armed and not off. The flag's third element is the program's request
  slots. Of the eligible steps the first ``shadow_first``, then every
  ``shadow_every``-th, are shadow steps (``w0_check.Schedule``), counted over
  every program. The executor hands the object to every worker, so every
  rank reads the same flag.
* S4, the action: a pre / post wrapper on ``Scheduler.update_from_output``
  reads rank 0's report (``model_runner_output.w0``, a ``W0Report``). On a
  "serve" step a missing report, another sequence number or a rank's fault fails
  the step's requests that are still known and not finished: before the stock
  body their tokens are dropped and their blocks from the true first write
  position (``num_computed_tokens - num_in_flight_tokens``, read before the
  stock body subtracts the step) are collected; after it those blocks are
  evicted from the prefix cache and the requests finish with
  ``FINISHED_ERROR``, each with one output carrying finish reason ERROR. A
  "serve" step every rank stayed out of ("did not run"), a faulted or disarmed
  shadow step, or a report reading disarmed serves stock's tokens and fails
  nothing. Any of them turns W0 off, every program at once: every later
  scheduler output carries None.
  The step already in flight under a batch queue of 2 is judged on its own
  report.

Both wrappers set ``__wrapped__`` and compose with ``VLLM_TPU_DEFER_FIN``'s in
either order; registered after it, W0's are outermost. The install hashes the
unwrapped ``Scheduler`` methods the hook's reading rests on and refuses on any
other source (W0 then stays off in serve mode). Engine-core process only.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import inspect
import sys
import time
from collections.abc import Callable, Sequence

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner import w0_check

logger = init_logger(__name__)

# The live requests a step may hold: from ``VLLM_TPU_W0_MIN_LIVE`` (33 unset:
# more than half the 256-row bucket) to the program's 64 slots.
MAX_LIVE = 64
# The request slots of the programs served beside the 64-slot one, each named
# by ``VLLM_TPU_W0_PROGRAM_<slots>`` with its floor ``VLLM_TPU_W0_MIN_LIVE_<slots>``.
SMALL_PROGRAM_SLOTS = (8, 16, 32)
# The request slots of the programs above the 64-slot one, each named by
# ``VLLM_TPU_W0_PROGRAM_<slots>``; each serves from the next smaller program's
# slots + 1 to its own.
LARGE_PROGRAM_SLOTS = (128,)
ROWS = 4
DRAFTS = 3
_PATCH_FLAG = "_tpu_w0_core_patch"
# sha256 of the unwrapped Scheduler methods (source, blank lines dropped, lines
# right-stripped) whose state the hook reads and calls: vLLM 0.31.0 (0.32.0's
# are the same).
METHOD_SHA256 = {
    "update_from_output": (
        "aee248e387bc9da5a35561c023f031085b20b78dbc05f2f4f03dc0185d8dd6d6"
    ),
    "_update_after_schedule": (
        "ffe2ddadd1dd07816862956b543efb554c9385b7616b49d3559eb2d83be4f17e"
    ),
    "finish_requests": (
        "9562af57f937bae4d2619e20a78f659d20329b91ccf8467289fce290e0cca476"
    ),
}


@dataclasses.dataclass(frozen=True)
class W0Report:
    """Rank 0's report on one step, on its reply. ``seq``: the flag's sequence
    number of the step it executed (None for an unflagged step); ``ran``: every
    rank ran the program; ``armed``: W0's agreed state after the step;
    ``faults``: {program rank: class} from the summary; ``capacity``:
    {program request slots: ("compare", snapshot root, {kind: constants})}
    on rank 0's first serving reply."""

    seq: int | None
    ran: bool
    armed: bool
    faults: dict = dataclasses.field(default_factory=dict)
    lines: tuple = ()
    capacity: dict | None = None
    # Why every rank left the flagged step to stock by a check that keeps W0
    # on (the operand guard), None otherwise.
    declined: str | None = None


@dataclasses.dataclass(frozen=True)
class ProgramRange:
    """The live requests a program serves (``min_live`` to ``max_live``) and
    its request slots."""

    min_live: int
    max_live: int
    slots: int


def source_sha256(fn) -> str:
    """The source hash of ``fn``'s own code (``inspect.getsource`` of a function
    follows ``__wrapped__``; of its code object it does not)."""
    src = inspect.getsource(fn.__code__)
    return hashlib.sha256(
        "\n".join(line.rstrip() for line in src.splitlines() if line.strip()).encode()
    ).hexdigest()


def version_check(cls) -> str:
    """'' when every hashed method of ``cls``, unwrapped, is the source the hook
    was written against, else why not."""
    bad = [
        n
        for n, sha in METHOD_SHA256.items()
        if source_sha256(inspect.unwrap(getattr(cls, n))) != sha
    ]
    return f"Scheduler.{', '.join(bad)} source differs from vLLM 0.31's" if bad else ""


def min_live_of() -> int:
    """``VLLM_TPU_W0_MIN_LIVE``: the fewest live requests a W0 step holds (1 to
    ``MAX_LIVE``); the step is the 256-row bucket at any live count."""
    n = int(envs.VLLM_TPU_W0_MIN_LIVE)
    if not 1 <= n <= MAX_LIVE:
        raise ValueError(f"VLLM_TPU_W0_MIN_LIVE {n}: expected 1 to {MAX_LIVE}")
    return n


def small_programs() -> dict[int, str]:
    """{request slots: program file} of the programs set beside the 64-slot
    one (``VLLM_TPU_W0_PROGRAM_<slots>``)."""
    got = {s: getattr(envs, f"VLLM_TPU_W0_PROGRAM_{s}") for s in SMALL_PROGRAM_SLOTS}
    return {s: f for s, f in got.items() if f}


def large_programs() -> dict[int, str]:
    """{request slots: program file} of the programs set above the 64-slot
    one (``VLLM_TPU_W0_PROGRAM_<slots>``)."""
    got = {s: getattr(envs, f"VLLM_TPU_W0_PROGRAM_{s}") for s in LARGE_PROGRAM_SLOTS}
    return {s: f for s, f in got.items() if f}


def min_live_small_of(slots: int) -> int:
    """``VLLM_TPU_W0_MIN_LIVE_<slots>``: the fewest live requests of a step of
    the ``slots``-slot program (1 to ``slots``) where it is the smallest
    program; above it a program starts past the next smaller one's slots."""
    name = f"VLLM_TPU_W0_MIN_LIVE_{slots}"
    n = int(getattr(envs, name))
    if not 1 <= n <= slots:
        raise ValueError(f"{name} {n}: expected 1 to {slots}")
    return n


def programs_of() -> tuple[ProgramRange, ...]:
    """The programs and their live ranges, smallest first: the 64-slot program
    alone from ``VLLM_TPU_W0_MIN_LIVE``; with smaller programs set, the
    smallest from its own floor to its slots and each larger one from the next
    smaller one's slots + 1 to its own (the 64-slot one from there to 64), so
    a live count goes to the smallest program that holds it. A program above
    64 slots serves from the next smaller one's slots + 1 to its own."""
    small = small_programs()
    out = []
    for s in sorted(small):
        lo = out[-1].slots + 1 if out else min_live_small_of(s)
        out.append(ProgramRange(lo, s, s))
    lo = out[-1].slots + 1 if out else min_live_of()
    out.append(ProgramRange(lo, MAX_LIVE, MAX_LIVE))
    for s in sorted(large_programs()):
        out.append(ProgramRange(out[-1].slots + 1, s, s))
    return tuple(out)


def band_of(slots: int) -> int:
    """The fewest live requests of the ``slots``-slot program's band
    (``programs_of``)."""
    return next(p.min_live for p in programs_of() if p.slots == slots)


def program_for(live: int, programs: Sequence[ProgramRange]) -> int | None:
    """The request slots of the program a step of ``live`` requests runs, or
    None when no program's range holds it."""
    for p in programs:
        if p.min_live <= live <= p.max_live:
            return p.slots
    return None


def ranges_line(programs: Sequence[ProgramRange]) -> str:
    return ", ".join(
        f"live {p.min_live} to {p.max_live} on the {p.slots}-slot program"
        for p in programs
    )


def capacity_check(desc):
    """The check a report's capacity description names: Compare's
    ``qsa_fill.capacity`` from the program's snapshot over each QSA kind's
    constants."""
    form, root, consts = desc
    if form != "compare":
        raise ValueError(
            f"capacity form {form!r}: serve mode needs Compare's qsa_fill.capacity"
        )
    if root not in sys.path:
        sys.path.insert(0, root)
    qf = importlib.import_module("bottomup.compose.qsa_fill")

    def check(ctx) -> str:
        for c in consts.values():
            why = qf.capacity(c, ctx)
            if why:
                return why
        return ""

    return check


class Core:
    """W0's state in the engine core: armed (on the first report reading
    armed), off with a reason, the eligible-step count of the shadow schedule,
    the step sequence number, each program's capacity check and the counters
    (decisions by program where there are two)."""

    def __init__(
        self,
        schedule: w0_check.Schedule,
        min_live: int = 33,
        programs: Sequence[ProgramRange] | None = None,
    ) -> None:
        self.schedule = schedule
        self.programs = tuple(programs or (ProgramRange(min_live, MAX_LIVE, MAX_LIVE),))
        self.armed = False
        self.off: str | None = None
        # {program request slots: its capacity check}.
        self.capacity: dict[int, Callable[[Sequence[int]], str]] = {}
        self.eligible = 0
        self.seq = 0
        self.decisions: dict[str, int] = {}
        # Decisions between two counters lines (``VLLM_TPU_W0_CORE_LOG_EVERY``).
        self.log_every = max(1, int(envs.VLLM_TPU_W0_CORE_LOG_EVERY))
        self.faults = 0
        self.failed = 0
        # {program request slots: [steps, request-steps]} of the "serve" steps
        # every rank ran with no fault: the steps W0 served and the sum of
        # their live requests.
        self.served: dict[int, list[int]] = {}

    def _note(self, key: str) -> None:
        self.decisions[key] = self.decisions.get(key, 0) + 1
        if sum(self.decisions.values()) % self.log_every == 0:
            self.log_counts("steps")

    def served_line(self) -> str:
        """The served steps and request-steps, in all and by program where
        there are several."""
        steps = sum(v[0] for v in self.served.values())
        req_steps = sum(v[1] for v in self.served.values())
        text = f"served steps {steps}; serve_req_steps {req_steps}"
        if len(self.programs) > 1:
            by = {
                p.slots: tuple(self.served.get(p.slots, (0, 0))) for p in self.programs
            }
            text += f" (by program slots: (steps, request-steps) {by})"
        return text

    def log_counts(self, when: str) -> None:
        logger.info(
            "q38 W0 CORE %s: decisions %s; faulted steps %d; requests failed %d; "
            "%s; armed %s; off %s",
            when,
            dict(sorted(self.decisions.items())),
            self.faults,
            self.failed,
            self.served_line(),
            self.armed,
            self.off,
        )

    def turn_off(self, why: str) -> None:
        if self.off is None:
            self.off = why
            logger.error("q38 W0 OFF (core): %s; every later step is stock's", why)
            self.log_counts("off")

    def _label(self, key: str, program: int) -> str:
        return key if len(self.programs) == 1 else f"{key}:{program}"

    def decide(self, so) -> tuple[str, int, int] | None:
        """``scheduler_output.w0`` for a step just scheduled: (kind, sequence
        number, the program's request slots), or None."""
        if self.off is not None or not self.armed:
            self._note("none:off" if self.off is not None else "none:unarmed")
            return None
        sched = so.num_scheduled_tokens
        program = program_for(len(sched), self.programs)
        if program is None:
            self._note("none:live")
            return None
        spec = so.scheduled_spec_decode_tokens
        if so.scheduled_encoder_inputs or any(
            t != ROWS or len(spec.get(r, ())) != DRAFTS for r, t in sched.items()
        ):
            self._note(self._label("none:window", program))
            return None
        cached = so.scheduled_cached_reqs
        ctx = dict(zip(cached.req_ids, cached.num_computed_tokens))
        ctx.update((r.req_id, r.num_computed_tokens) for r in so.scheduled_new_reqs)
        live = [ctx.get(r, 0) for r in sched]
        if min(live) <= 0:
            self._note(self._label("none:no_state", program))
            return None
        if self.capacity[program](live):
            self._note(self._label("none:capacity", program))
            return None
        kind = "shadow" if self.schedule.shadow(self.eligible) else "serve"
        self.eligible += 1
        self.seq += 1
        self._note(self._label(kind, program))
        return kind, self.seq, program

    def read_state(self, rep: W0Report | None) -> None:
        """Arms on the first report reading armed (with every program's
        capacity constants), and turns W0 off on a report reading disarmed
        after that."""
        if rep is None or self.off is not None:
            return
        want = {p.slots for p in self.programs}
        if rep.capacity is not None and not self.capacity:
            t = time.perf_counter()
            if set(rep.capacity) != want:
                self.turn_off(
                    f"capacity constants for programs {sorted(rep.capacity)}, the "
                    f"core routes to {sorted(want)}"
                )
                return
            try:
                self.capacity = {
                    n: capacity_check(desc) for n, desc in rep.capacity.items()
                }
            except Exception as e:  # noqa: BLE001 - W0 stays unarmed, stock serves
                self.turn_off(f"no capacity check: {type(e).__name__}: {e}")
                return
            logger.info(
                "q38 W0 CORE capacity: %s (%.1f ms to load)",
                {n: desc[0] for n, desc in sorted(rep.capacity.items())},
                1e3 * (time.perf_counter() - t),
            )
        if rep.armed and not self.armed and want <= set(self.capacity):
            self.armed = True
            logger.info(
                "q38 W0 CORE ARMED: schedule %s; %s",
                dataclasses.asdict(self.schedule),
                ranges_line(self.programs),
            )
        elif not rep.armed and self.armed:
            self.turn_off(f"rank 0 reports W0 disarmed at step {rep.seq}")

    def before(self, sched, so, mro):
        """At ``update_from_output``'s entry: what the stock body must not do
        for a faulted "serve" step (its requests' tokens are dropped), and what
        to do after it; None on any other step."""
        from vllm.v1.request import RequestStatus

        rep = getattr(mro, "w0", None)
        self.read_state(rep)
        flag = getattr(so, "w0", None)
        if flag is None:
            return None
        kind, seq = flag[0], flag[1]
        if rep is None or rep.seq != seq:
            faults = {"report": "missing" if rep is None else f"for step {rep.seq}"}
        elif rep.faults:
            faults = rep.faults
        else:
            if kind == "serve" and rep.ran:
                got = self.served.setdefault(flag[2], [0, 0])
                got[0] += 1
                got[1] += len(so.num_scheduled_tokens)
            if not rep.ran and rep.declined:
                self._note(self._label(f"declined:{rep.declined}", flag[2]))
            elif not rep.ran:
                self.turn_off(
                    f"{kind} step {seq} did not run on the ranks; stock served it"
                )
            return None
        self.faults += 1
        if kind != "serve":
            self.turn_off(f"shadow step {seq} faulted ({faults}); stock served it")
            return None
        reqs = [
            r
            for r in so.num_scheduled_tokens
            if (q := sched.requests.get(r)) is not None and not q.is_finished()
        ]
        blocks: set[int] = set()
        groups = sched.kv_cache_config.kv_cache_groups
        for r in reqs:
            q = sched.requests[r]
            if q.status != RequestStatus.RUNNING:
                continue
            first = q.num_computed_tokens - q.num_in_flight_tokens
            for g, ids in enumerate(sched.kv_cache_manager.get_block_ids(r)):
                blocks.update(
                    b for b in ids[first // groups[g].kv_cache_spec.block_size :] if b
                )
        index = getattr(mro, "req_id_to_index", None) or {
            r: i for i, r in enumerate(mro.req_ids)
        }
        tokens = mro.sampled_token_ids
        for r in reqs:
            i = index.get(r)
            if tokens and i is not None and i < len(tokens):
                tokens[i] = []
        return seq, reqs, blocks, faults

    def after(self, sched, act, out: dict) -> None:
        """After the stock body of a faulted "serve" step: evicts, fails the
        requests, turns W0 off."""
        from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
        from vllm.v1.request import RequestStatus

        seq, reqs, blocks, faults = act
        sched.kv_cache_manager.evict_blocks(blocks)
        failed = sched.finish_requests(reqs, RequestStatus.FINISHED_ERROR)
        for q in failed:
            if q.client_index not in out:
                out[q.client_index] = EngineCoreOutputs(outputs=[])
            out[q.client_index].outputs.append(
                EngineCoreOutput(
                    request_id=q.request_id,
                    new_token_ids=[],
                    finish_reason=q.get_finished_reason(),
                    events=q.take_events(),
                    trace_headers=q.trace_headers,
                )
            )
        self.failed += len(failed)
        logger.error(
            "q38 W0 STEP FAULT (core): serve step %d reported %s; %d requests "
            "failed with an error, %d blocks evicted",
            seq,
            faults,
            len(failed),
            len(blocks),
        )
        self.turn_off(f"serve step {seq} faulted ({faults})")


CORE: Core | None = None


def make_schedule(orig):
    def schedule(self, *args, **kwargs):
        so = orig(self, *args, **kwargs)
        core = CORE
        so.w0 = core.decide(so) if core is not None else None
        return so

    setattr(schedule, _PATCH_FLAG, True)
    schedule.__wrapped__ = orig  # pyrefly: ignore[missing-attribute]
    return schedule


def make_update_from_output(orig):
    def update_from_output(
        self, scheduler_output, model_runner_output, *args, **kwargs
    ):
        core = CORE
        act = (
            core.before(self, scheduler_output, model_runner_output)
            if core is not None
            else None
        )
        out = orig(self, scheduler_output, model_runner_output, *args, **kwargs)
        if core is not None and act is not None:
            core.after(self, act, out)
        return out

    setattr(update_from_output, _PATCH_FLAG, True)
    update_from_output.__wrapped__ = orig  # pyrefly: ignore[missing-attribute]
    return update_from_output


def patch_w0_core() -> None:
    """engine_core stage; a no-op unless ``VLLM_TPU_W0`` names serve."""
    global CORE
    try:
        mode, schedule = w0_check.parse_options(envs.VLLM_TPU_W0)
    except ValueError:
        return
    if mode != "serve":
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler.update_from_output, _PATCH_FLAG, False):
        return
    try:
        programs = programs_of()
    except ValueError as e:
        logger.warning("q38 W0 core NOT INSTALLED: %s; every step is stock's", e)
        return
    why = version_check(Scheduler)
    if why:
        logger.warning(
            "q38 W0 core NOT INSTALLED: %s; every step is stock's in serve mode", why
        )
        return
    CORE = Core(schedule, programs=programs)
    Scheduler.schedule = make_schedule(Scheduler.schedule)
    Scheduler.update_from_output = make_update_from_output(Scheduler.update_from_output)
    logger.info(
        "q38 W0 core installed: serve-mode decisions in schedule() (%s), faults "
        "read in update_from_output()",
        ranges_line(programs),
    )
