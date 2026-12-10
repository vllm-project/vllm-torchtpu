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
"""Point-to-point hand-off of activations between pipeline stages.

Each device sends the output of a forward to the device that holds the same
token rows in the next stage, its column, with ``torch.distributed.isend``,
and that device takes it with ``irecv``. A transfer involves only the two
devices at its ends and runs no program on either: the receiver posts a
landing buffer, and once the sender's data is ready the runtime copies it
there. So a stage waits only for its own input, never for the other stages
to reach the same point, and a forward moves on as soon as it is done.

A pipeline over several TPU slices (``pp_slices``) has a torch.distributed
world per slice and no ICI between them, so the hop from the last stage of
one slice to the first stage of the next goes over TCP instead
(``pp_dcn_link``): the sender copies its output to host memory and writes
it to the receiving host, which uploads it to a fresh device tensor. A copy
to the host completes only after everything the device was given before
it, so the sender starts it as it stages the forward's outputs, right
behind the forward and ahead of its fence.

What travels is the sum of hidden states and residual, one tensor in the
model dtype, plus any side tensor such as a sparse model's top-k table. The
next stage starts from that sum and a zero residual, one kept per padded
token count. Its first norm adds hidden states and residual in float32,
normalizes that sum, and keeps it rounded to the model dtype as the new
residual. Given the rounded sum and a zero residual, the norm keeps the
identical residual but normalizes a sum rounded once more than in a
single-stage model: a relative difference of at most 2^-8 per element for
bfloat16. Sending the sum halves the bytes on the link; sending both
tensors would reproduce the single-stage arithmetic exactly.

A forward is one runner forward over one token chunk. Every stage runs the
same sequence of forwards, so a count of transfers kept by each process
numbers them alike on every stage; the warmup is transfer 1 and each
forward takes the next number, which, with the tensor's place, gives the
tag it travels with. A step without tokens runs no forward and transfers
nothing.

A receive names the exact shape it takes. Every stage gets a scheduler step
before it runs any forward of it, and the padded token count of each
forward follows from the step, so at the start of the step (``begin_step``)
a stage queues one receive per forward with those counts, before it
prepares its inputs; a forward started without one (the warmup forwards)
posts its own. A posting thread posts the queued receives in order: a post
blocks until the landing buffer is allocated, a receive flag is taken and
the receive is published to the store, and the thread that prepares the
step waits for none of it; a forward waits only until its own receive is
posted. The posted tensor is bound to a fresh landing buffer. The receiver
does not wait for the data on the host: the forward reads the tensor, and
the runtime runs the forward once the data has landed. A receive over TCP
posts nothing: it holds the posting thread until the data has arrived and
its upload has started, so a forward that waits for its receive to be
posted waits for its input; the forward reads the tensor, and the runtime
runs it once the upload is done. Its host buffer is given back once the
forward has completed, as a receive frees its flag.

A device has 8 receive flags, and a receive posted beyond them stalls its
sender without an error. A receive holds its flag until its data has
landed, which the host sees once the forward that read it has completed:
end_forward records a fence after every forward, on the last stage too,
and the send thread advances ``landed_through`` once that fence completes.
The posting thread posts a transfer only while at most 7 receive calls are
posted whose forwards have not completed, so a step of many forwards, or a
large depth, waits in that thread rather than stalling the sender.
``check_buffered_receives`` refuses a depth that, with one forward per step,
could hold more than 7 at once. Receives over TCP take no flag but keep the
same bound, which also bounds the device memory their tensors hold and the
host buffers their uploads read.

Each direction of a hop between two stages goes through a link
(``HopLink``), which moves a transfer in three steps: the receiving stage
takes a forward's input from the link's ``receive``; the sending stage gives
the forward's outputs to the link's ``stage`` right behind the forward, and
what ``stage`` returns to the link's ``send`` once the forward has completed.
``IciLink`` is the link between two devices of one torch.distributed world:
its ``receive`` posts ``irecv`` calls, its ``stage`` returns the outputs
themselves and its ``send`` calls ``isend``. ``DcnLink`` is the link of a hop
between two slices. A helper thread that fails closes both links, so the
stage across a TCP link fails at once instead of waiting for data, and the
hand-off reports the first failure, not the closed links that follow it.

The sender hands its output on from a helper thread. end_forward submits the
ops that produce the outgoing tensors, has the link stage them, records a
device fence and queues the transfer; the helper waits on the fence and
has the link send it, which over ICI calls ``isend`` for each tensor and
waits until the copies are done, keeping the tensors alive until then. The
last stage queues the fence alone, which the helper only waits on.
``isend`` returns only once the receiver has posted the matching receive:
that is the credit, a stage cannot send a forward before the next stage has
taken up its step. Over TCP the credit is the room left in the
connections' socket buffers, which the receiver frees as it reads. At most
``depth`` forwards wait in a stage's queue, the one being sent included;
end_forward blocks until there is room, which bounds the memory a stage
that runs ahead holds for its outputs. The engine keeps more steps in
flight than the pipeline has stages (``pp_engine.buffered_extra_steps``),
so stage 0 has its next forward queued while the engine core prepares the
following step.

Nothing here needs the stages to issue matching launches: past the warm-up,
which waits for its device once before it sends, a stage of several chips
neither drains its device nor waits at a world barrier before a hand-off,
and the only programs a stage runs across its devices are its forwards.
"""

import math
import threading
from collections import deque
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

import torch
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.distributed.pp_dcn_link import DcnLink
from vllm_torchtpu.distributed.pp_engine import buffered_extra_steps
from vllm_torchtpu.distributed.pp_link import HopLink
from vllm_torchtpu.distributed.pp_slices import (
    SlicedPipelineGroup,
    in_slice_pipeline_group,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.tracing.annotation import TraceAnnotation
from vllm_torchtpu.utils import fresh_buffer

if TYPE_CHECKING:
    from torch_tpu._internal.stream.streams import TpuEvent

logger = init_logger(__name__)

# The intermediate tensors every stage passes on.
HIDDEN_STATES = "hidden_states"
RESIDUAL = "residual"

# Tags are C ints; transfer numbers wrap well before they would overflow one.
_TAG_SPAN = 1 << 30
_TPU_LANES = 128

_LIBTPU_REQUIREMENT = (
    "The pipeline hand-off needs a libtpu whose transfers between hosts "
    "land in the posted receive, as libtpu 0.0.50 and later do with "
    "torch_tpu 0.2.0 and later"
)

# Receive calls a device may have posted whose data has not landed, each
# counted until the forward that read it has completed. A device has 8
# receive flags, and a receive posted beyond them stalls its sender without
# an error; the hand-off keeps one spare.
_MAX_RECEIVES = 7


def pp_rank_flags(parallel_config: Any) -> tuple[bool, bool]:
    """(is_first_stage, is_last_stage) for this worker."""
    if parallel_config.pipeline_parallel_size <= 1:
        return True, True
    from vllm.distributed.parallel_state import get_pp_group

    group = get_pp_group()
    return bool(group.is_first_rank), bool(group.is_last_rank)


def _flush(tensors: tuple[torch.Tensor, ...]) -> None:
    """Submits the pending ops producing ``tensors`` without blocking."""
    from torch_tpu._internal.sync import sync

    sync.synchronize(list(tensors), wait=False)


def _fence() -> "TpuEvent":
    """Records a device event for all work submitted so far."""
    from torch_tpu._internal.stream.streams import TpuEvent

    event = TpuEvent()
    event.record()
    return event


def buffered_receives_posted(stages: int, depth: int, carried: int = 1) -> int:
    """The most receive calls a device of a ``stages``-stage pipeline
    with ``depth`` can have posted whose data has not landed, with one forward
    per step and ``carried`` tensors per forward.

    A stage posts a step's receives when it begins the step. The last stage
    holds no others: it waits for each step's sampled tokens before it
    takes the next. A stage that sends also holds the receives of at most
    ``depth`` earlier forwards: end_forward waits while that many are
    unsent, and a forward is sent only after it has run on the data it
    received. No stage holds more than the steps the engine keeps in
    flight: ``stages`` plus ``pp_engine.buffered_extra_steps``.

    At run time every device holds its posted receives to _MAX_RECEIVES,
    whether a step queues them ahead or a forward posts its own, so a step
    of more forwards, or a larger depth, waits there instead.
    """
    if stages < 2:
        return 0
    held = 1 if stages == 2 else min(stages + buffered_extra_steps(stages), depth + 1)
    return carried * held


def check_buffered_receives(stages: int, depth: int, carried: int = 1) -> None:
    """Raises ValueError when a device could have more receives posted than
    the hand-off allows."""
    posted = buffered_receives_posted(stages, depth, carried)
    if posted > _MAX_RECEIVES:
        raise ValueError(
            f"TPU_PP_HANDOFF_DEPTH={depth} lets a device of a {stages}-stage "
            f"pipeline post {posted} receives at once ({carried} per forward); "
            "at most 8 receives can be outstanding per device, and the "
            "hand-off keeps one spare. Lower TPU_PP_HANDOFF_DEPTH."
        )


def hbm_reserve_bytes(
    max_rows: int,
    template: dict[str, tuple[tuple[int, ...], torch.dtype]],
    depth: int,
    zero_residual_rows: int,
) -> int:
    """An upper bound on the device memory a stage's hand-off holds beyond the
    model and the KV cache. Outgoing: up to ``depth`` forwards queued for
    sending plus the one end_forward holds while it waits for room, each
    the tensors the hand-off carries at ``max_rows`` rows. Landing: up to
    _MAX_RECEIVES posted receives, each one carried tensor at ``max_rows``
    rows. Zero residuals: one per padded row count the runner can hand a
    forward, ``zero_residual_rows`` rows in all. The first stage posts no
    receives and the last sends nothing, so they hold less."""

    def row_bytes(key: str) -> int:
        shape, dtype = template[key]
        return math.prod(shape) * dtype.itemsize

    carried = [key for key in template if key != RESIDUAL]
    outgoing = (depth + 1) * max_rows * sum(row_bytes(key) for key in carried)
    landing = (
        _MAX_RECEIVES * max_rows * max((row_bytes(key) for key in carried), default=0)
    )
    zero = zero_residual_rows * row_bytes(RESIDUAL) if RESIDUAL in template else 0
    return outgoing + landing + zero


def _first_and_last(x: torch.Tensor) -> tuple[float, float]:
    """Reads a received tensor's first and last element on the host; the
    runtime runs the read after the data has landed."""
    flat = x.reshape(-1)
    return float(flat[0].item()), float(flat[-1].item())


def _rank_digits(rank: int) -> tuple[float, float]:
    """The two rows of the warm-up transfer for engine rank ``rank``: its
    digits in base 256, each plus one so a buffer of zeros never matches.
    Every dtype the hand-off carries holds 1 to 256 exactly."""
    return float(rank // 256 + 1), float(rank % 256 + 1)


def _hint(link: "HopLink | None") -> str:
    """The self-test hint of ``link``, as a sentence to append."""
    hint = link.self_test_hint if link is not None else ""
    return f" {hint}." if hint else ""


class IciLink(HopLink):
    """One direction of a hop between two devices of one torch.distributed
    world, whose devices share a slice's ICI, on one host or several:
    ``isend`` to ``peer``, or ``irecv`` from it, one tagged transfer per
    carried tensor."""

    def __init__(
        self,
        peer: int,
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
        device: torch.device,
    ):
        self.peer = peer
        # The row shape and dtype of each carried tensor, in carried order.
        self.specs = specs
        # A PJRT copy requires the same physical layout at both ends. For
        # widths that do not fill a TPU lane tile, XLA can choose opposite
        # minor dimensions for the sum and the receive buffer. Pack those
        # activations as a vector with a single dimension order.
        self.pack_hidden = specs[0][0][0] % _TPU_LANES != 0
        self.device = device

    def _tag(self, transfer: int, index: int) -> int:
        return (transfer * len(self.specs) + index) % _TAG_SPAN

    def receive(self, transfer: int, rows: int) -> tuple[torch.Tensor, ...]:
        """Posts the receives of one transfer of ``rows`` rows and returns
        the tensors they land in."""
        import torch.distributed as dist

        received = []
        for index, (shape, dtype) in enumerate(self.specs):
            size = (rows, *shape)
            if index == 0 and self.pack_hidden:
                size = (rows * shape[0],)
            tensor = torch.empty(size, dtype=dtype, device=self.device)
            # The returned work does not wait for the data; the forward that
            # reads the tensor runs after it lands.
            dist.irecv(tensor, src=self.peer, tag=self._tag(transfer, index))
            received.append(tensor)
        return tuple(received)

    def stage(self, tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """What ``send`` hands on for a forward's outputs: the outputs
        themselves, which the runtime copies device to device."""
        return tensors

    def send(self, transfer: int, staged: tuple[torch.Tensor, ...]) -> None:
        """Sends one transfer's tensors and returns when the copies are
        done."""
        import torch.distributed as dist

        works = [
            dist.isend(x, dst=self.peer, tag=self._tag(transfer, i))
            for i, x in enumerate(staged)
        ]
        for work in works:
            assert work is not None
            work.wait()

    def landed(self, transfer: int) -> None:
        """A receive holds no memory of the link's once its data is in the
        posted tensor."""

    def close(self) -> None:
        """A posted receive lands or is dropped with the process; there is
        nothing to end."""

    @property
    def self_test_hint(self) -> str:
        return _LIBTPU_REQUIREMENT


class PPBuffered:
    def __init__(
        self,
        device: torch.device,
        max_rows: int,
        template: dict[str, tuple[tuple[int, ...], torch.dtype]],
        depth: int = 2,
    ):
        from vllm.distributed.parallel_state import get_pp_group

        from vllm_torchtpu.distributed.pcp import get_pcp_rank, get_pcp_world_size

        group = get_pp_group()
        self.rank = int(group.rank_in_group)
        self.size = int(group.world_size)
        self.last = self.size - 1
        # The pipeline group of a device holds its column of every stage:
        # the devices that hold the same token rows, in engine ranks.
        ranks = [int(rank) for rank in group.ranks]
        self.global_rank = ranks[self.rank]
        self.prev = ranks[self.rank - 1] if self.rank > 0 else None
        self.next = ranks[self.rank + 1] if self.rank < self.last else None
        self.column = get_pcp_rank()
        self.columns = get_pcp_world_size()
        extras = [key for key in template if key not in (HIDDEN_STATES, RESIDUAL)]
        if (
            set(template) != {HIDDEN_STATES, RESIDUAL, *extras}
            or template[HIDDEN_STATES] != template[RESIDUAL]
            or any(len(template[key][0]) != 1 for key in (HIDDEN_STATES, *extras))
        ):
            raise ValueError(
                "the pipeline hand-off carries hidden_states and residual, "
                "two [tokens, hidden] tensors of one dtype, plus any number "
                "of [tokens, width] side tensors; the model's intermediate "
                f"tensors are {template}"
            )
        if depth < 1:
            raise ValueError(f"the hand-off needs a depth of at least 1, got {depth}")
        check_buffered_receives(self.size, depth, 1 + len(extras))
        # The first is the activation sum; the rest are side data a stage
        # passes on unchanged. Every stage builds from the same template,
        # so the order matches across stages.
        self.carried = (HIDDEN_STATES, *extras)
        self.template = dict(template)
        self.device = device
        specs = tuple(self.template[key] for key in self.carried)
        # The transport of the hop from the previous stage and of the hop to
        # the next one: over ICI to a stage of this device's torch world, in
        # its ranks; over TCP to a stage of another slice.
        in_slice = in_slice_pipeline_group()
        stage = int(in_slice.rank_in_group)
        peers = [int(rank) for rank in in_slice.ranks]

        def tcp(src: int, dst: int) -> DcnLink:
            # Only a sliced pipeline has a hop out of the torch world.
            assert isinstance(group, SlicedPipelineGroup)
            return DcnLink(
                group.store,
                src,
                dst,
                self.global_rank,
                specs,
                device,
                timeout=group.timeout,
            )

        self._inbound: HopLink | None = None
        self._outbound: HopLink | None = None
        if self.prev is not None:
            self._inbound = (
                IciLink(peers[stage - 1], specs, device)
                if stage > 0
                else tcp(self.prev, self.global_rank)
            )
        if self.next is not None:
            self._outbound = (
                IciLink(peers[stage + 1], specs, device)
                if stage < len(peers) - 1
                else tcp(self.global_rank, self.next)
            )
        self.max_rows = int(max_rows)
        self.depth = int(depth)
        # Transfers started: the warmup's, then one per forward.
        self.transfers = 0
        # The last transfer whose receives this stage has posted.
        self.posted_through = 0
        # The last transfer whose forward, or the warmup's check, has
        # completed on the device, so the receives it read have landed.
        self.landed_through = 0
        self.forwards = 0
        self.sent = 0
        # Receives queued ahead of their forwards: (transfer, rows, the
        # tensors they land in once posted).
        self._posted: deque[tuple[int, int, Future[tuple[torch.Tensor, ...]]]] = deque()
        # The transfer of the forward between start_forward and end_forward.
        self._current = 0
        # Sends queued for the helper thread, the one in progress first:
        # (transfer, tensors, fence); the last stage queues no tensors.
        self._cv = threading.Condition()
        self._sends: deque[tuple[int, tuple[torch.Tensor, ...], TpuEvent]] = deque()
        self._closing = False
        # The first failure of a helper thread: the thread and its error. A
        # failure closes the links, so the other thread may fail after it on
        # a closed link; that consequence is not kept.
        self._failure: tuple[str, BaseException] | None = None
        self._thread: threading.Thread | None = None
        # Receives queued for the posting thread, in transfer order. It
        # shares the send thread's condition and closing flag.
        self._to_post: deque[tuple[int, int, Future[tuple[torch.Tensor, ...]]]] = (
            deque()
        )
        self._post_thread: threading.Thread | None = None
        # Zero residuals by padded token count, each allocated whole on first
        # use and handed to every forward of that count: the model only reads
        # the residual, so it stays zero and no forward launches a program to
        # make one. A view of one larger tensor would be copied out by a
        # program before every forward. The runner pads every forward to one
        # of its token buckets and its hand-off warmup runs each of them, so
        # this holds sum(buckets) x hidden x dtype size bytes of HBM: about
        # 64 MiB for buckets of 16 to 8192 rows of 2048 bfloat16 values. The
        # KV-cache budget reserves them (hbm_reserve_bytes).
        self._zero_residuals: dict[int, torch.Tensor] = {}
        logger.info(
            "PP buffered: rank %d/%d column %d/%d (global rank %d, from %s, to %s), "
            "depth %d, hand-off carries %s",
            self.rank,
            self.size,
            self.column,
            self.columns,
            self.global_rank,
            self.prev,
            self.next,
            self.depth,
            ", ".join(
                f"{key}[rows, {template[key][0][0]}] {template[key][1]}"
                for key in self.carried
            ),
        )

    def _post(self, transfer: int, rows: int) -> tuple[torch.Tensor, ...]:
        """Posts the receives of one transfer of ``rows`` rows and returns
        the tensors they land in."""
        assert self._inbound is not None
        self._check_rows(transfer, rows)
        if transfer != self.posted_through + 1:
            raise RuntimeError(
                f"PP buffered rank {self.rank}: posting transfer {transfer} after "
                f"{self.posted_through}"
            )
        received = self._inbound.receive(transfer, rows)
        self.posted_through = transfer
        return received

    def _check_rows(self, transfer: int, rows: int) -> None:
        if not 0 < rows <= self.max_rows:
            raise RuntimeError(
                f"PP buffered rank {self.rank}: transfer {transfer} of {rows} rows, "
                f"the hand-off holds 1 to {self.max_rows}"
            )

    def _fail(self, thread: str, error: BaseException) -> bool:
        """Keeps ``error`` of the ``thread`` thread as the hand-off's failure
        unless another came first, and says whether it did; called with the
        lock held."""
        if self._failure is not None:
            return False
        self._failure = (thread, error)
        return True

    def _raise_failure(self) -> None:
        with self._cv:
            self._raise_failure_locked()

    def _raise_failure_locked(self) -> None:
        if self._failure is not None:
            thread, error = self._failure
            raise RuntimeError(
                f"PP buffered rank {self.rank}: the {thread} thread failed"
            ) from error

    def warmup(self) -> None:
        """One small transfer of every carried tensor from each device to
        the same column of the next stage, over the hop's link, carrying the
        sender's global rank, its rank in the engine, as two digits
        (``_rank_digits``); checks that what arrived came from the same
        column of the previous stage."""
        assert self.transfers == 0 and not self._posted
        self.transfers = 1
        rows = 2
        # The link whose step runs, which a failure points at.
        active = self._inbound
        try:
            received: tuple[torch.Tensor, ...] = ()
            # Every stage posts before it sends. A post over ICI returns at
            # once and a send waits only for the next stage's post; a post
            # over TCP returns once the data has arrived, so the first stage
            # of a slice sends after the slices before it.
            if self.prev is not None:
                received = self._post(self.transfers, rows)
            if self._outbound is not None:
                active = self._outbound
                digits = _rank_digits(self.global_rank)
                sent = tuple(
                    torch.tensor(digits, dtype=self.template[key][1])[:, None]
                    .expand(rows, *self.template[key][0])
                    .contiguous()
                    .to(self.device)
                    for key in self.carried
                )
                if isinstance(self._outbound, IciLink) and self._outbound.pack_hidden:
                    sent = (fresh_buffer(sent[0].reshape(-1)), *sent[1:])
                _flush(sent)
                staged = self._outbound.stage(sent)
                # The send reads what staging queued on the device, so the
                # device must be done with it: at warm-up this waits for the
                # whole device, once.
                _fence().synchronize()
                self._outbound.send(self.transfers, staged)
            active = self._inbound
            got = [_first_and_last(x) for x in received]
        except Exception as exc:
            raise RuntimeError(
                f"PP buffered rank {self.rank}: the hand-off self-test failed."
                f"{_hint(active)}"
            ) from exc
        if self.prev is None:
            return
        # Reading the received tensors waited for their data to land.
        self.landed_through = self.transfers
        assert self._inbound is not None
        self._inbound.landed(self.transfers)
        want = _rank_digits(self.prev)
        for key, values in zip(self.carried, got):
            if values != want:
                raise RuntimeError(
                    f"PP buffered rank {self.rank}: hand-off self-test tensor "
                    f"{key!r} received {values}, expected {want} from global "
                    f"rank {self.prev}.{_hint(self._inbound)}"
                )

    def begin_step(self, rows_per_forward: list[int]) -> None:
        """Called before the first forward of a scheduler step with the
        padded token count of each of its forwards; on every stage but the
        first, queues their receives for the posting thread and returns
        without waiting for them to be posted."""
        self._raise_failure()
        if self._posted:
            raise RuntimeError(
                f"PP buffered rank {self.rank}: {len(self._posted)} receives were "
                "posted for forwards that never ran"
            )
        if self.rank == 0 or not rows_per_forward:
            return
        # With nothing queued ahead, every receive this stage asked for has
        # been posted, and the posting thread is idle.
        queued: list[tuple[int, int, Future[tuple[torch.Tensor, ...]]]] = []
        for transfer, rows in enumerate(rows_per_forward, self.posted_through + 1):
            self._check_rows(transfer, rows)
            queued.append((transfer, rows, Future()))
        if self._post_thread is None:
            self._post_thread = threading.Thread(
                target=self._post_loop, name="pp-buffered-post", daemon=True
            )
            self._post_thread.start()
        with self._cv:
            self._to_post.extend(queued)
            self._cv.notify_all()
        self._posted.extend(queued)

    def _has_room(self, transfer: int) -> bool:
        """Whether posting ``transfer`` keeps at most _MAX_RECEIVES receive
        calls posted whose forwards have not completed; called with the
        lock held."""
        outstanding = (transfer - self.landed_through) * len(self.carried)
        return outstanding <= _MAX_RECEIVES

    def _post_stops(self) -> bool:
        """Whether the posting thread stops: the hand-off closes, or its send
        thread failed, which also fails what is queued for posting."""
        return self._closing or self._failure is not None

    def _post_loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._to_post) or self._post_stops())
                if not self._post_stops():
                    transfer = self._to_post[0][0]
                    if not self._has_room(transfer):
                        with TraceAnnotation("PP:PostThrottled"):
                            self._cv.wait_for(
                                lambda t=transfer: self._post_stops()
                                or self._has_room(t)
                            )
                if self._post_stops():
                    # The forwards these were queued for will not run.
                    for *_, landing in self._to_post:
                        landing.cancel()
                    self._to_post.clear()
                    return
                transfer, rows, landing = self._to_post.popleft()
            try:
                with TraceAnnotation("PP:PostReceives"):
                    received = self._post(transfer, rows)
            except BaseException as exc:  # re-raised on the worker thread
                with self._cv:
                    closing = self._closing
                    failed = [landing, *(queued[2] for queued in self._to_post)]
                    self._to_post.clear()
                    # Nothing after it can be posted in order.
                    first = not closing and self._fail("posting", exc)
                if closing:
                    # close() ended the link this receive waited on, and the
                    # forwards these were queued for will not run.
                    for future in failed:
                        future.cancel()
                    return
                self._log_failure("posting", transfer, exc, first)
                for future in failed:
                    future.set_exception(exc)
                self._close_links()
                return
            landing.set_result(received)

    def _wait_posted(
        self, landing: Future[tuple[torch.Tensor, ...]]
    ) -> tuple[torch.Tensor, ...]:
        """Waits until the posting thread has posted a transfer's receives
        and returns the tensors they land in."""
        with TraceAnnotation("PP:WaitPosted"):
            landing.exception()
        # A thread that fails a landing keeps its failure first, so this
        # raises it.
        self._raise_failure()
        return landing.result()

    def start_forward(self, rows: int) -> IntermediateTensors | None:
        """Called before each forward with its padded token count. Returns
        the incoming activations (None on the first stage)."""
        self._raise_failure()
        self.transfers += 1
        self.forwards += 1
        self._current = self.transfers
        if self.rank == 0:
            return None
        if self._posted:
            transfer, posted_rows, landing = self._posted.popleft()
            received = self._wait_posted(landing)
        else:
            # A forward whose receives were not queued ahead posts them
            # itself, within the bound the posting thread keeps.
            transfer, posted_rows = self.transfers, rows
            with self._cv:
                if not self._has_room(transfer):
                    with TraceAnnotation("PP:PostThrottled"):
                        self._cv.wait_for(
                            lambda: self._failure is not None
                            or self._has_room(transfer)
                        )
                self._raise_failure_locked()
            try:
                received = self._post(transfer, rows)
            except BaseException:
                # A helper thread that failed closed the link this receive
                # waited on; its failure is the cause.
                self._raise_failure()
                raise
        if transfer != self.transfers or posted_rows != rows:
            raise RuntimeError(
                f"PP buffered rank {self.rank}: forward {self.transfers} of {rows} "
                f"rows found the receive of transfer {transfer} posted for "
                f"{posted_rows} rows"
            )
        tensors = dict(zip(self.carried, received))
        if isinstance(self._inbound, IciLink) and self._inbound.pack_hidden:
            tensors[HIDDEN_STATES] = fresh_buffer(
                tensors[HIDDEN_STATES].reshape(rows, -1)
            )
        # The residual is zero: the sum arrived as the hidden states.
        zero = self._zero_residuals.get(rows)
        if zero is None:
            shape, dtype = self.template[RESIDUAL]
            zero = torch.zeros((rows, *shape), dtype=dtype, device=self.device)
            self._zero_residuals[rows] = zero
        # The compiled forward reads it and returns new tensors, and the cache
        # keeps a reference, so it is never written to or donated.
        tensors[RESIDUAL] = zero
        return IntermediateTensors(tensors)

    def end_forward(self, tensors: dict[str, torch.Tensor] | None, rows: int) -> None:
        """Called after the forward with its outgoing activations (None on
        the last stage); queues them for the next stage."""
        self._raise_failure()
        if self.rank == self.last:
            # The send thread only waits for the forward to complete, which
            # frees the receives it read.
            self._queue_send(self._current, (), _fence())
            return
        assert tensors is not None
        missing = [key for key in self.carried if key not in tensors]
        if missing:
            raise RuntimeError(
                f"PP buffered rank {self.rank}: the forward produced no "
                f"{missing} to hand on"
            )
        # Summed in the model dtype; see the module docstring.
        total = tensors[HIDDEN_STATES] + tensors[RESIDUAL]
        outgoing = (total, *(tensors[key] for key in self.carried[1:]))
        # Sending a view would build its copy on the send thread; the copy is
        # made here, on the thread that traces the step.
        outgoing = tuple(x if x._base is None else x.clone() for x in outgoing)
        wrong = {
            key: tuple(x.shape)
            for key, x in zip(self.carried, outgoing)
            if x.shape[0] != rows
        }
        if wrong:
            raise RuntimeError(
                f"PP buffered rank {self.rank}: forward {self._current} of {rows} "
                f"rows hands on {wrong}"
            )
        if isinstance(self._outbound, IciLink) and self._outbound.pack_hidden:
            outgoing = (fresh_buffer(total.reshape(-1)), *outgoing[1:])
        _flush(outgoing)
        assert self._outbound is not None
        # Staged before the fence is recorded, so the fence covers whatever
        # staging queues on the device.
        try:
            staged = self._outbound.stage(outgoing)
        except BaseException:
            # The link a failed helper thread closed; its failure is the cause.
            self._raise_failure()
            raise
        self._queue_send(self._current, staged, _fence())

    def _queue_send(
        self, transfer: int, outgoing: tuple[torch.Tensor, ...], fence: "TpuEvent"
    ) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._send_loop, name="pp-buffered-send", daemon=True
            )
            self._thread.start()
        with self._cv:
            # A fence alone holds no outputs and waits for no room.
            if outgoing and len(self._sends) >= self.depth and self._failure is None:
                with TraceAnnotation("PP:SendQueueFull"):
                    self._cv.wait_for(
                        lambda: len(self._sends) < self.depth
                        or self._failure is not None
                    )
            self._raise_failure_locked()
            self._sends.append((transfer, outgoing, fence))
            self._cv.notify_all()

    def _send(
        self, transfer: int, outgoing: tuple[torch.Tensor, ...], fence: "TpuEvent"
    ) -> None:
        """Sends one transfer once its tensors are computed and returns when
        the copies are done; runs on the send thread. Once the fence shows
        the transfer's forward completed, its receives count as landed."""
        with TraceAnnotation("PP:Send"):
            fence.synchronize()
            # Before the posting thread may post past this transfer, so the
            # receives it lets through can reuse what the link takes back.
            if self._inbound is not None:
                self._inbound.landed(transfer)
            with self._cv:
                self.landed_through = transfer
                self._cv.notify_all()
            if outgoing:
                assert self._outbound is not None
                self._outbound.send(transfer, outgoing)

    def _send_loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._sends) or self._closing)
                if not self._sends:
                    return
                # Stays queued, and counts against the depth, until sent.
                transfer = self._sends[0][0]
            error: BaseException | None = None
            first = False
            try:
                self._send(*self._sends[0])
            except BaseException as exc:  # re-raised on the worker thread
                error = exc
            with self._cv:
                if error is not None:
                    first = self._fail("send", error)
                    self._sends.clear()
                    # The posting thread stops, so the forwards waiting for
                    # receives it has not posted fail with this error.
                    for *_, landing in self._to_post:
                        landing.set_exception(error)
                    self._to_post.clear()
                    self._cv.notify_all()
                else:
                    # Releases the tensors: the copies are done.
                    _, outgoing, _ = self._sends.popleft()
                    if outgoing:
                        self.sent += 1
                    self._cv.notify_all()
            if error is not None:
                self._log_failure("send", transfer, error, first)
                self._close_links()
                return

    def _log_failure(
        self, thread: str, transfer: int, error: BaseException, first: bool
    ) -> None:
        if first:
            logger.error(
                "PP buffered rank %d: the %s thread failed at transfer %d",
                self.rank,
                thread,
                transfer,
                exc_info=error,
            )
        else:
            logger.info(
                "PP buffered rank %d: the %s thread stopped at transfer %d after "
                "the hand-off failed: %s",
                self.rank,
                thread,
                transfer,
                error,
            )

    def _close_links(self) -> None:
        """Closes both links after a helper thread failed, so the stage across
        a TCP link fails at once instead of waiting for data."""
        for link in (self._inbound, self._outbound):
            if link is not None:
                link.close()

    def close(self) -> None:
        """Drops the receives still queued, whose forwards will not run,
        waits until every queued send is done, stops the helper threads,
        closes the links, and raises a failure of either thread. A receive in
        progress may wait for a forward the previous stage will not run, so
        the inbound link closes before the posting thread is joined. The
        helper threads are daemon threads, so close is for tests and
        explicit shutdown."""
        threads = [t for t in (self._post_thread, self._thread) if t is not None]
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        if self._inbound is not None:
            self._inbound.close()
        for thread in threads:
            thread.join()
        if self._outbound is not None:
            self._outbound.close()
        self._post_thread = self._thread = None
        self._closing = False
        self._raise_failure()
