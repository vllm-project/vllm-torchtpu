# SPDX-License-Identifier: Apache-2.0
"""EP-DP lockstep shapes, agreed two steps ahead by a background all-reduce.

Under expert parallelism the DP ranks reduce partial expert outputs across one
another, so every rank must enter a step's collectives with the same shapes:
the token bucket, the number of forward chunks, the per-chunk request count
that sizes the draft forward, and the draft and encoder flags. Each rank's
scheduler decides its own work, so the ranks agree these on vLLM's CPU DP
group. A blocking all-reduce costs a host-bound decode step 1.45 ms for 16
ranks on two hosts, plus the wait for the slowest rank, on every step.

So no step waits on its own agreement. After step k's last launch every rank
contributes a bound on its step k+2 (`StepAgreement.end`) to an asynchronous
all-reduce, which completes while the host runs step k+1; step k+2 reads it
before its first launch and runs at the agreed bound once a local check
confirms that its work fits (`begin`). A rank that cannot bound that step says
so, and the step agrees its exact shape before its launch: it is the one step
with a blocking all-reduce. The ranks' hosts drift at most two steps apart.

The bound comes from the rank's scheduler, which alone knows its next steps
(`gated_schedule`). Once every running request has finished its prompt, vLLM
schedules each at most 1 + its draft count, at most 1 + num_spec_tokens,
whatever the drafts' acceptance. A finished request only shrinks a later
step, and its rows become padding.

A request whose KV a prefill server computed runs no more rows than a running
one, so on a decode server it needs no agreement of its own: the bound counts
request slots, the running requests plus the waiting ones of this kind, filled
up to the token bucket they pad to anyway. The schedules it covers admit such
requests into the free slots. Without that, at 40 arrivals/s nearly every step
of 16 ranks had one somewhere and paid the blocking all-reduce.

Any other new work (a prompt to compute, an encoder input) breaks the bound, so
the scheduler announces it two schedules ahead: it admits that work only on a
step that neither of the two previous schedules bounded, and holds a running
request rolled back to a prefill between schedules (a failed KV load) on a
bounded step as well. It therefore enters at most two steps after it becomes
admissible, on a step whose shape is agreed before its launch.

Two premises of vLLM's DP engine loop carry the bound. Each step's bound is
the rank's latest schedule's (`_dp_next_bound`): a step that schedules
nothing, or an idle engine iteration that runs no schedule, publishes the
bound of the schedule before it, whose slots the gate history still holds. And an engine that empties its last request schedules once more with
nothing running, so the bound an idle rank publishes is the empty one.

With VLLM_TPU_SHM_DP_ALLREDUCE the ranks instead agree every step's shape
before its launch (ahead 0) through a shared-memory table
(`shm_allreduce.py`), which needs every DP rank on one x86_64 host; the
scheduler then admits new work on any step.
"""

import collections
import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any

import torch

# Steps between a step's closing all-reduce and the step whose shape it agrees.
AHEAD = 2

# Set by `gated_schedule` on every SchedulerOutput: per request slot of the step
# AHEAD schedules on, the most tokens it runs; None when that step may carry
# work no slot bounds (a prompt chunk, an encoder input).
NEXT_STEP_TOKENS = "tpu_dp_next_step_tokens"

# Forward-context key (`additional_kwargs`): the token rows every DP rank runs
# for each stage of this forward, agreed ahead. Absent on a step whose
# shape was agreed before its launch, where a stage that narrows its rows must
# agree its own count.
AGREED_ROWS = "tpu_dp_agreed_rows"


@dataclasses.dataclass(frozen=True)
class StepShape:
    """The collective shape of one lockstep step.

    A reduced shape holds the maximum over ranks of each field, and the minimum
    over ranks in `min_tokens`, `min_reqs` and `shard`; a rank's own shape holds
    its own counts in both. `shard`: every rank samples its target rows on the
    vocab-parallel head slices (`TPUModelRunner._shard_samples_eligible`). A
    bound never promises it, so only a step agreed before its launch shards.
    """

    tokens: int
    chunks: int
    reqs: int
    encoder: bool
    proposals: bool
    context: bool
    min_tokens: int
    min_reqs: int
    shard: bool = False

    @classmethod
    def local(
        cls,
        tokens: int,
        chunks: int,
        reqs: int,
        *,
        encoder: bool = False,
        proposals: bool = False,
        context: bool = False,
        shard: bool = False,
    ) -> "StepShape":
        """One rank's shape."""
        return cls(
            tokens, chunks, reqs, encoder, proposals, context, tokens, reqs, shard
        )

    def fits(self, agreed: "StepShape") -> bool:
        """Whether this rank's step runs inside the `agreed` collectives."""
        return (
            self.tokens <= agreed.tokens
            and self.chunks <= agreed.chunks
            and self.reqs <= agreed.reqs
            and self.encoder <= agreed.encoder
            and self.proposals <= agreed.proposals
            and self.context <= agreed.context
            and self.shard >= agreed.shard
        )

    def encode(self) -> list[int]:
        """The MAX all-reduce operand; minima ride as negated maxima."""
        return [
            self.tokens,
            self.chunks,
            self.reqs,
            int(self.encoder),
            int(self.proposals),
            int(self.context),
            -self.min_tokens,
            -self.min_reqs,
            -int(self.shard),
        ]

    @classmethod
    def decode(cls, values: Sequence[int]) -> "StepShape":
        """The shape `encode` reduced over the ranks."""
        (
            tokens,
            chunks,
            reqs,
            encoder,
            proposals,
            context,
            neg_tokens,
            neg_reqs,
            neg_shard,
        ) = (int(v) for v in values)
        return cls(
            tokens,
            chunks,
            reqs,
            bool(encoder),
            bool(proposals),
            bool(context),
            -neg_tokens,
            -neg_reqs,
            bool(-neg_shard),
        )


_IDLE = StepShape.local(0, 0, 0)
_WIDTH = len(_IDLE.encode())


@dataclasses.dataclass(frozen=True)
class _Reduction:
    """An all-reduce in flight; Gloo reads and writes `operand` until done."""

    operand: torch.Tensor
    work: Any

    def wait(self) -> list[int]:
        self.work.wait()
        return self.operand.tolist()


class StepAgreement:
    """One rank's side of the agreement AHEAD steps ahead.

    Every step calls `begin` before its first launch and `end` after its last,
    in the same order on every rank.

    With `blocking_reduce`, an in-place MAX all-reduce that returns once every
    rank has contributed (the shared-memory table), every step agrees its own
    shape in `begin` (ahead 0), and `end` only keeps the re-layout fields for
    the next step's reduction.
    """

    def __init__(
        self,
        group: Any,
        blocking_reduce: Callable[[torch.Tensor], None] | None = None,
    ) -> None:
        self._group = group
        self._blocking_reduce = blocking_reduce
        # Ahead 0: the re-layout fields the last `end` published.
        self._relayout_out: tuple[int, ...] = (0, 0, 0)
        # The closing all-reduces of the last AHEAD steps, oldest first.
        self._in_flight: collections.deque[_Reduction] = collections.deque()
        # Whether the last `begin` agreed its shape before launch.
        self.synchronous = True
        # The expert re-layout fields of the reduction the last `begin` read.
        self.relayout: tuple[int, ...] = (0, 0, 0)
        # The reduced `extra` of the last `begin`; empty if agreed ahead.
        self.extra: list[int] = []

    def begin(self, local: StepShape, extra: Sequence[int] = ()) -> StepShape:
        """This step's DP-wide shape.

        Args:
            local: this rank's shape.
            extra: words every rank passes, as many on every step, reduced with
                the shape (MAX) whenever this step agrees its own.

        Raises:
            RuntimeError: this rank's step exceeds the shape agreed AHEAD
                steps earlier; its collectives would not pair with its peers'.
        """
        if self._blocking_reduce is not None:
            operand = torch.tensor(
                [*local.encode(), *self._relayout_out, *extra], dtype=torch.int64
            )
            self._blocking_reduce(operand)
            values = operand.tolist()
            self.relayout = tuple(values[_WIDTH : _WIDTH + 3])
            self.extra = values[_WIDTH + 3 :]
            self.synchronous = True
            return StepShape.decode(values[:_WIDTH])
        agreed = None
        if len(self._in_flight) == AHEAD:
            values = self._in_flight.popleft().wait()
            self.relayout = tuple(values[1 + _WIDTH :])
            if not values[0]:
                agreed = StepShape.decode(values[1 : 1 + _WIDTH])
        self.synchronous = agreed is None
        self.extra = []
        if agreed is None:
            values = self._all_reduce([*local.encode(), *extra]).wait()
            self.extra = values[_WIDTH:]
            return StepShape.decode(values[:_WIDTH])
        if not local.fits(agreed):
            raise RuntimeError(
                f"DP step {local} exceeds the shape agreed {AHEAD} steps "
                f"earlier {agreed}"
            )
        return agreed

    def end(self, bound: StepShape | None, relayout: Sequence[int]) -> None:
        """Start agreeing the step AHEAD steps on from every rank's `bound`
        (None: unbounded); the all-reduce runs while the host goes on."""
        if self._blocking_reduce is not None:
            self._relayout_out = tuple(int(v) for v in relayout)
            return
        values = [int(bound is None), *(bound or _IDLE).encode(), *relayout]
        self._in_flight.append(self._all_reduce(values))

    def _all_reduce(self, values: list[int]) -> _Reduction:
        operand = torch.tensor(values, dtype=torch.int64)
        work = torch.distributed.all_reduce(
            operand,
            op=torch.distributed.ReduceOp.MAX,
            group=self._group,
            async_op=True,
        )
        return _Reduction(operand, work)


def next_step_bound(
    tokens: Sequence[int] | None,
    max_tokens: int,
    count_chunks: Callable[[Sequence[int]], tuple[int, int]],
) -> StepShape | None:
    """A rank's bound on its next step from its scheduler's `NEXT_STEP_TOKENS`.

    Args:
        tokens: the scheduler's per-slot token bounds, or None.
        max_tokens: the largest token bucket; the scheduler's token budget
            never exceeds it.
        count_chunks: (forward chunks, largest chunk's request count) for a
            batch of per-request token counts.
    """
    if tokens is None:
        return None
    chunks, reqs = count_chunks(tokens)
    busy = bool(tokens)
    return StepShape.local(
        min(sum(tokens), max_tokens), chunks, reqs, proposals=busy, context=busy
    )


def lockstep_enabled(parallel_config: Any) -> bool:
    """Whether DP ranks pair their expert-parallel collectives every step."""
    from vllm_torchtpu import utils

    return (
        utils.get_dp_size(parallel_config) > 1
        and parallel_config.enable_expert_parallel
    )


def _slot_tokens(scheduler: Any) -> int:
    """The most tokens one decode step gives a request past its prompt."""
    return 1 + scheduler.num_spec_tokens


def _running_fits_slots(scheduler: Any) -> bool:
    """Whether every running request stays within one slot from here on.

    vLLM schedules a running request num_tokens_with_spec +
    num_output_placeholders - num_computed_tokens tokens (before budget
    clamps); a decoding request keeps that at 1 + its draft count, at most
    1 + num_spec_tokens. A request in its prompt, or rolled back further, does
    not fit: its next chunk may carry any token count and encoder inputs.
    """
    return all(
        request.num_computed_tokens >= request.num_prompt_tokens
        and request.num_tokens_with_spec
        + request.num_output_placeholders
        - request.num_computed_tokens
        <= _slot_tokens(scheduler)
        for request in scheduler.running
    )


def _enters_in_slot(scheduler: Any, request: Any) -> bool:
    """Whether admitting this waiting request runs at most one slot of tokens:
    its KV has arrived from a prefill server, or its load is yet to start."""
    from vllm.v1.request import RequestStatus

    if request.has_encoder_inputs:
        return False
    if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
        # A failed load recomputes its prompt; an inexact one replays a window.
        skips_replay = getattr(scheduler.connector, "skips_prefix_replay", None)
        if request.request_id in scheduler.failed_recving_kv_req_ids or (
            scheduler.prefix_replay_tokens
            and not (skips_replay and skips_replay(request))
        ):
            return False
    if request.num_computed_tokens > 0:
        left = request.num_tokens - request.num_computed_tokens
        return left <= _slot_tokens(scheduler)
    config = scheduler.vllm_config.kv_transfer_config
    params = request.kv_transfer_params
    return bool(
        config is not None
        and config.is_kv_consumer
        and params
        and not params.get("_remote_kv_processed")
    )


def _admissible(scheduler: Any) -> list[Any]:
    """The requests the next schedule could take out of waiting."""
    from vllm.v1.request import RequestStatus

    active = len(scheduler.running) + scheduler.num_waiting_for_streaming_input
    if active >= scheduler.max_num_active_reqs:
        return []
    return [
        request
        for queue in (scheduler.kv_holding_waiting, scheduler.waiting)
        for request in queue
        if request.status != RequestStatus.WAITING_FOR_STREAMING_REQ
        and (
            request.status != RequestStatus.WAITING_FOR_REMOTE_KVS
            or request.request_id in scheduler.finished_recving_kv_req_ids
        )
    ]


def _promised_slots(scheduler: Any) -> int | None:
    """Request slots covering this rank's step AHEAD schedules on, or None."""
    config = scheduler.vllm_config.kv_transfer_config
    if config is not None and config.is_kv_producer and not config.is_kv_consumer:
        # A prefill server only runs prompts. A promise would hold the next one,
        # and its whole rank, for AHEAD ~90 ms steps to save a ~1.5 ms reduce.
        return None
    entering = _admissible(scheduler)
    if not _running_fits_slots(scheduler) or not all(
        _enters_in_slot(scheduler, request) for request in entering
    ):
        return None
    running = len(scheduler.running)
    most = max(running, scheduler.max_num_active_reqs)
    slots = min(running + len(entering), most)
    if slots == 0:
        return 0  # An idle rank must not hold its peers' drafts on.
    # The step pads to a token bucket: its unused rows are free slots.
    size = _slot_tokens(scheduler)
    for bucket in scheduler.vllm_config.compilation_config.compile_sizes:
        if bucket >= slots * size:
            return min(bucket // size, most)
    return slots


def gated_schedule(
    scheduler: Any, schedule: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    """Run `schedule` within the slots its rank promised for this step.

    A step is announced when none of the AHEAD schedules before it promised
    slots (`NEXT_STEP_TOKENS`); the first steps are announced, and admit
    anything. Any other step admits only requests that enter in a slot, while
    this step's promise and the next step's have one free. If a running request
    was rolled back to a prefill it schedules nothing, and announces a later
    step.
    """
    from vllm.v1.core.sched.interface import PauseState

    # The slots each of the last AHEAD schedules promised, oldest first.
    promised = getattr(scheduler, "_tpu_dp_slots", (None,) * AHEAD)
    slots = min((n for n in promised if n is not None), default=None)
    held = slots is not None and not _running_fits_slots(scheduler)
    saved = (
        scheduler._pause_state,
        scheduler.max_num_active_reqs,
        scheduler.max_num_scheduled_tokens,
    )
    if held:
        scheduler._pause_state = PauseState.PAUSED_ALL
    elif slots is not None:
        if saved[0] == PauseState.UNPAUSED and not all(
            _enters_in_slot(scheduler, request) for request in _admissible(scheduler)
        ):
            scheduler._pause_state = PauseState.PAUSED_NEW
        scheduler.max_num_active_reqs = min(saved[1], slots)
        # Also bounds a load that falls back to computing its prompt.
        scheduler.max_num_scheduled_tokens = min(
            saved[2], max(slots, 1) * _slot_tokens(scheduler)
        )
    try:
        output = schedule(scheduler, *args, **kwargs)
    finally:
        (
            scheduler._pause_state,
            scheduler.max_num_active_reqs,
            scheduler.max_num_scheduled_tokens,
        ) = saved
    promise = None if held else _promised_slots(scheduler)
    scheduler._tpu_dp_slots = (*promised[1:], promise)
    tokens = None if promise is None else [_slot_tokens(scheduler)] * promise
    setattr(output, NEXT_STEP_TOKENS, tokens)
    return output


def install_admission_gate() -> None:
    """Gate vLLM's Scheduler.schedule on an EP-DP lockstep engine core."""
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler.schedule
    if getattr(original, "_tpu_dp_gate", False):
        return

    @functools.wraps(original)
    def schedule(self: Any, *args: Any, **kwargs: Any) -> Any:
        from vllm_torchtpu import envs

        # Steps agreed before their launch (VLLM_TPU_SHM_DP_ALLREDUCE) take new
        # work on any step.
        if (
            not lockstep_enabled(self.vllm_config.parallel_config)
            or envs.VLLM_TPU_SHM_DP_ALLREDUCE
        ):
            return original(self, *args, **kwargs)
        return gated_schedule(self, original, *args, **kwargs)

    schedule._tpu_dp_gate = True  # type: ignore[attr-defined]
    Scheduler.schedule = schedule
