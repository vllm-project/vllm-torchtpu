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
"""Point-to-point buffered hand-off for looping pipeline schedules.

Generalizes ``pp_buffered.PPBuffered`` to cyclic stage routes such as GLM-5.4
Looping PP4 (``PP0 -> PP1 -> PP2 -> PP1 -> PP2 -> PP3``), where loop stages
(``PP1`` and ``PP2``) execute multiple passes per microbatch over distinct
directed channels:

* Each directed edge in ``plan.hops`` gets its own disjoint tag namespace
  (``tag_offset=hop.channel_id``, ``tag_stride=len(plan.hops)``) and its own
  send queue/thread so forward and return edges on ``PP1 <-> PP2`` never
  head-of-line block each other.
* All inbound channels on a device share one hardware receive-flag budget
  (``_MAX_RECEIVES = 7``), with per-channel reservations so one inbound channel
  can never starve the other and deadlock the loop.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import TYPE_CHECKING

import torch
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.distributed.pp_buffered import (
    _MAX_RECEIVES,
    HIDDEN_STATES,
    RESIDUAL,
    IciLink,
    _fence,
    _first_and_last,
    _flush,
    _rank_digits,
)
from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.models.vllm.glm_loop.layout import GlmLoopPPHop, GlmLoopPPPlan
from vllm_torchtpu.tracing.annotation import TraceAnnotation

if TYPE_CHECKING:
    from torch_tpu._internal.stream.streams import TpuEvent

logger = init_logger(__name__)


class _OutboundChannel:
    """Async send queue for one directed outbound hop."""

    def __init__(
        self,
        hop: GlmLoopPPHop,
        peer_rank: int,
        carried_keys: tuple[str, ...],
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
        device: torch.device,
        num_channels: int,
        depth: int,
        on_error: threading.Event,
    ) -> None:
        self.hop = hop
        self.peer_rank = peer_rank
        self.carried_keys = carried_keys
        self.specs = specs
        self.depth = depth
        self.link = IciLink(
            peer_rank,
            specs,
            device,
            tag_offset=hop.channel_id,
            tag_stride=num_channels,
        )
        self.transfers = 0
        self.sent = 0
        self._cv = threading.Condition()
        self._queue: deque[tuple[int, tuple[torch.Tensor, ...], TpuEvent]] = deque()
        self._closing = False
        self._failure: BaseException | None = None
        self._on_error = on_error
        self._thread: threading.Thread | None = None

    def enqueue(
        self,
        transfer: int,
        staged: tuple[torch.Tensor, ...],
        fence: TpuEvent,
        on_fence: object | None = None,
    ) -> None:
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._loop,
                name=f"pp-loop-send-ch{self.hop.channel_id}",
                daemon=True,
            )
            self._thread.start()
        with self._cv:
            if len(self._queue) >= self.depth and self._failure is None:
                with TraceAnnotation("PP:SendQueueFull"):
                    self._cv.wait_for(
                        lambda: len(self._queue) < self.depth
                        or self._failure is not None
                        or self._closing
                    )
            self.raise_if_failed_locked()
            self._queue.append((transfer, staged, fence))
            self._cv.notify_all()

    def raise_if_failed_locked(self) -> None:
        if self._failure is not None:
            raise RuntimeError(
                f"LoopPPBuffered send channel {self.hop.channel_id} failed"
            ) from self._failure

    def raise_if_failed(self) -> None:
        with self._cv:
            self.raise_if_failed_locked()

    def _loop(self) -> None:
        while True:
            with self._cv:
                self._cv.wait_for(lambda: bool(self._queue) or self._closing)
                if not self._queue:
                    return
                transfer, staged, fence = self._queue[0]
            try:
                with TraceAnnotation("PP:Send"):
                    fence.synchronize()
                    self.link.send(transfer, staged)
            except BaseException as exc:
                with self._cv:
                    self._failure = exc
                    self._queue.clear()
                    self._cv.notify_all()
                self._on_error.set()
                logger.error(
                    "LoopPPBuffered send channel %d failed at transfer %d",
                    self.hop.channel_id,
                    transfer,
                    exc_info=exc,
                )
                return
            with self._cv:
                self._queue.popleft()
                self.sent += 1
                self._cv.notify_all()

    def close(self) -> None:
        with self._cv:
            self._closing = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        self.link.close()
        self.raise_if_failed()


class _InboundChannel:
    """Inbound receive link for one directed hop."""

    def __init__(
        self,
        hop: GlmLoopPPHop,
        peer_rank: int,
        carried_keys: tuple[str, ...],
        specs: tuple[tuple[tuple[int, ...], torch.dtype], ...],
        device: torch.device,
        num_channels: int,
    ) -> None:
        self.hop = hop
        self.peer_rank = peer_rank
        self.carried_keys = carried_keys
        self.specs = specs
        self.link = IciLink(
            peer_rank,
            specs,
            device,
            tag_offset=hop.channel_id,
            tag_stride=num_channels,
        )
        self.transfers = 0
        self.outstanding_flags = 0


def loop_pp_hbm_reserve_bytes(
    max_rows: int,
    hop_templates: dict[int, dict[str, tuple[tuple[int, ...], torch.dtype]]],
    residual_spec: tuple[tuple[int, ...], torch.dtype],
    depth: int,
    zero_residual_rows: int,
) -> int:
    """Upper bound on device HBM held by a stage's ``LoopPPBuffered``."""

    def _row_bytes(spec: tuple[tuple[int, ...], torch.dtype]) -> int:
        shape, dtype = spec
        return math.prod(shape) * dtype.itemsize

    outgoing = 0
    max_tensor_row_bytes = 0
    for template in hop_templates.values():
        per_row = sum(_row_bytes(spec) for spec in template.values())
        outgoing += (depth + 1) * max_rows * per_row
        for spec in template.values():
            max_tensor_row_bytes = max(max_tensor_row_bytes, _row_bytes(spec))
    landing = _MAX_RECEIVES * max_rows * max_tensor_row_bytes
    zero = zero_residual_rows * _row_bytes(residual_spec)
    return outgoing + landing + zero


class LoopPPBuffered:
    """Buffered point-to-point hand-off for cyclic looping pipelines."""

    def __init__(
        self,
        plan: GlmLoopPPPlan,
        device: torch.device,
        max_rows: int,
        hidden_spec: tuple[tuple[int, ...], torch.dtype],
        topk_spec: tuple[tuple[int, ...], torch.dtype] | None = None,
        cycle_input_key: str = "glm_loop_cycle_input",
        topk_key: str = "topk_indices",
        depth: int = 2,
    ) -> None:
        from vllm.distributed.parallel_state import get_pp_group

        from vllm_torchtpu.distributed.pp_slices import (
            SlicedPipelineGroup,
            in_slice_pipeline_group,
        )

        group = get_pp_group()
        if isinstance(group, SlicedPipelineGroup):
            raise NotImplementedError(
                "Looping pipeline parallelism does not support multi-slice "
                "pp_slices yet; run all PP stages within one ICI slice."
            )
        in_slice = in_slice_pipeline_group()
        peers = [int(r) for r in in_slice.ranks]
        if len(peers) != plan.pp_size:
            raise RuntimeError(
                f"LoopPPBuffered expects {plan.pp_size} stages in the slice "
                f"pipeline group, got {len(peers)}"
            )
        self.plan = plan
        self.rank = plan.pp_rank
        self.size = plan.pp_size
        self.global_rank = peers[self.rank]
        self.device = device
        self.max_rows = int(max_rows)
        self.depth = max(1, int(depth))
        self.hidden_spec = hidden_spec
        self.topk_spec = topk_spec
        self.cycle_input_key = cycle_input_key
        self.topk_key = topk_key
        self._error_event = threading.Event()
        self._zero_residuals: dict[int, torch.Tensor] = {}

        # Shared receive-flag tracker for this device (hardware limit: 8 flags,
        # keep 1 spare -> _MAX_RECEIVES = 7).
        self._flag_cv = threading.Condition()
        self._total_outstanding_flags = 0
        self._fence_queue: deque[tuple[_InboundChannel, int, TpuEvent]] = deque()
        self._fence_closing = False
        self._fence_failure: BaseException | None = None
        self._fence_thread: threading.Thread | None = None

        num_channels = len(plan.hops)
        self._inbound: dict[int, _InboundChannel] = {}
        self._outbound: dict[int, _OutboundChannel] = {}

        for pass_idx in range(plan.num_passes):
            in_hop = plan.incoming_hop(pass_idx)
            if in_hop is not None:
                keys, specs = self._hop_carried(in_hop)
                self._inbound[pass_idx] = _InboundChannel(
                    hop=in_hop,
                    peer_rank=peers[in_hop.src_stage],
                    carried_keys=keys,
                    specs=specs,
                    device=device,
                    num_channels=num_channels,
                )
            out_hop = plan.outgoing_hop(pass_idx)
            if out_hop is not None:
                keys, specs = self._hop_carried(out_hop)
                self._outbound[pass_idx] = _OutboundChannel(
                    hop=out_hop,
                    peer_rank=peers[out_hop.dst_stage],
                    carried_keys=keys,
                    specs=specs,
                    device=device,
                    num_channels=num_channels,
                    depth=self.depth,
                    on_error=self._error_event,
                )

        # Verify that every inbound channel can simultaneously hold at least
        # one full transfer inside the 7-flag device budget.
        min_flags = sum(len(ch.specs) for ch in self._inbound.values())
        if min_flags > _MAX_RECEIVES:
            raise ValueError(
                f"LoopPPBuffered rank {self.rank} needs at least {min_flags} "
                f"receive flags across its inbound channels, exceeding the "
                f"device budget of {_MAX_RECEIVES}."
            )

        logger.info(
            "Loop PP buffered: stage %d/%d (global rank %d), passes=%d, "
            "inbound=%s, outbound=%s, depth=%d",
            self.rank,
            self.size,
            self.global_rank,
            plan.num_passes,
            {
                p: (ch.hop.channel_id, ch.hop.src_stage, ch.carried_keys)
                for p, ch in self._inbound.items()
            },
            {
                p: (ch.hop.channel_id, ch.hop.dst_stage, ch.carried_keys)
                for p, ch in self._outbound.items()
            },
            self.depth,
        )

    def _hop_carried(
        self, hop: GlmLoopPPHop
    ) -> tuple[tuple[str, ...], tuple[tuple[tuple[int, ...], torch.dtype], ...]]:
        keys: list[str] = [HIDDEN_STATES]
        specs: list[tuple[tuple[int, ...], torch.dtype]] = [self.hidden_spec]
        if hop.carries_topk:
            if self.topk_spec is None:
                raise RuntimeError(
                    f"Hop {hop} carries topk_indices but no topk_spec was provided."
                )
            keys.append(self.topk_key)
            specs.append(self.topk_spec)
        if hop.carries_cycle_input:
            keys.append(self.cycle_input_key)
            specs.append(self.hidden_spec)
        return tuple(keys), tuple(specs)

    def _raise_if_failed(self) -> None:
        if self._fence_failure is not None:
            raise RuntimeError(
                f"LoopPPBuffered rank {self.rank}: fence thread failed"
            ) from self._fence_failure
        for ch in self._outbound.values():
            ch.raise_if_failed()

    def _zero_residual(self, rows: int) -> torch.Tensor:
        zero = self._zero_residuals.get(rows)
        if zero is None:
            shape, dtype = self.hidden_spec
            zero = torch.zeros((rows, *shape), dtype=dtype, device=self.device)
            self._zero_residuals[rows] = zero
        return zero

    def _reserve_flags(self, ch: _InboundChannel) -> None:
        """Reserve ``len(ch.specs)`` receive flags without starving sibling channels."""
        need = len(ch.specs)
        # Keep enough spare flags for any sibling inbound channel that has 0
        # flags currently posted so a forward edge can never starve the return
        # edge on PP1/PP2.
        sibling_reserve = sum(
            len(other.specs)
            for other in self._inbound.values()
            if other is not ch and other.outstanding_flags == 0
        )
        limit = _MAX_RECEIVES - sibling_reserve
        with self._flag_cv:
            if self._total_outstanding_flags + need > limit:
                with TraceAnnotation("PP:PostThrottled"):
                    self._flag_cv.wait_for(
                        lambda: (
                            self._total_outstanding_flags + need
                            <= _MAX_RECEIVES
                            - sum(
                                len(other.specs)
                                for other in self._inbound.values()
                                if other is not ch and other.outstanding_flags == 0
                            )
                            or self._fence_failure is not None
                            or self._error_event.is_set()
                        )
                    )
            self._raise_if_failed()
            self._total_outstanding_flags += need
            ch.outstanding_flags += need

    def _release_flags(self, ch: _InboundChannel, count: int) -> None:
        with self._flag_cv:
            ch.outstanding_flags -= count
            self._total_outstanding_flags -= count
            self._flag_cv.notify_all()

    def _enqueue_fence_release(self, ch: _InboundChannel, fence: TpuEvent) -> None:
        if self._fence_thread is None:
            self._fence_thread = threading.Thread(
                target=self._fence_loop,
                name=f"pp-loop-fence-r{self.rank}",
                daemon=True,
            )
            self._fence_thread.start()
        with self._flag_cv:
            self._fence_queue.append((ch, len(ch.specs), fence))
            self._flag_cv.notify_all()

    def _fence_loop(self) -> None:
        while True:
            with self._flag_cv:
                self._flag_cv.wait_for(
                    lambda: bool(self._fence_queue) or self._fence_closing
                )
                if not self._fence_queue:
                    return
                ch, count, fence = self._fence_queue.popleft()
            try:
                fence.synchronize()
            except BaseException as exc:
                with self._flag_cv:
                    self._fence_failure = exc
                    self._fence_queue.clear()
                    self._flag_cv.notify_all()
                self._error_event.set()
                logger.error(
                    "LoopPPBuffered rank %d fence thread failed",
                    self.rank,
                    exc_info=exc,
                )
                return
            self._release_flags(ch, count)

    def warmup(self) -> None:
        """Self-test every directed hop in ``plan.hops`` in route order."""
        rows = 2
        for hop in self.plan.hops:
            in_ch = (
                self._inbound.get(hop.dst_pass) if hop.dst_stage == self.rank else None
            )
            out_ch = (
                self._outbound.get(hop.src_pass) if hop.src_stage == self.rank else None
            )
            if in_ch is None and out_ch is None:
                continue
            received: tuple[torch.Tensor, ...] = ()
            if in_ch is not None:
                in_ch.transfers += 1
                received = in_ch.link.receive(in_ch.transfers, rows)
            if out_ch is not None:
                out_ch.transfers += 1
                digits = _rank_digits(self.global_rank)
                sent = tuple(
                    torch.tensor(digits, dtype=dtype)[:, None]
                    .expand(rows, *shape)
                    .contiguous()
                    .to(self.device)
                    for shape, dtype in out_ch.specs
                )
                _flush(sent)
                staged = out_ch.link.stage(sent)
                _fence().synchronize()
                out_ch.link.send(out_ch.transfers, staged)
            if in_ch is not None:
                got = [_first_and_last(x) for x in received]
                want = _rank_digits(in_ch.peer_rank)
                for key, values in zip(in_ch.carried_keys, got):
                    if values != want:
                        raise RuntimeError(
                            f"LoopPPBuffered rank {self.rank} ch {hop.channel_id} "
                            f"tensor {key!r} received {values}, expected {want} "
                            f"from rank {in_ch.peer_rank}."
                        )

    def start_pass(self, pass_idx: int, rows: int) -> IntermediateTensors | None:
        """Post inbound receive for ``pass_idx`` and return incoming tensors."""
        self._raise_if_failed()
        if not 0 < rows <= self.max_rows:
            raise RuntimeError(
                f"LoopPPBuffered rank {self.rank}: pass {pass_idx} rows={rows} "
                f"outside [1, {self.max_rows}]"
            )
        in_ch = self._inbound.get(pass_idx)
        if in_ch is None:
            return None
        self._reserve_flags(in_ch)
        in_ch.transfers += 1
        received = in_ch.link.receive(in_ch.transfers, rows)
        tensors = dict(zip(in_ch.carried_keys, received))
        tensors[RESIDUAL] = self._zero_residual(rows)
        return IntermediateTensors(tensors)

    def end_pass(
        self,
        pass_idx: int,
        tensors: dict[str, torch.Tensor] | None,
        rows: int,
    ) -> None:
        """Send outbound outputs of ``pass_idx`` and release inbound receive flags."""
        self._raise_if_failed()
        in_ch = self._inbound.get(pass_idx)
        out_ch = self._outbound.get(pass_idx)

        if out_ch is None:
            fence = _fence()
            if in_ch is not None:
                self._enqueue_fence_release(in_ch, fence)
            return

        assert tensors is not None
        missing = [k for k in out_ch.carried_keys if k not in tensors]
        if missing:
            raise RuntimeError(
                f"LoopPPBuffered rank {self.rank} pass {pass_idx}: missing "
                f"outgoing keys {missing} (have {sorted(tensors)})"
            )
        hidden = tensors[HIDDEN_STATES]
        residual = tensors.get(RESIDUAL)
        total = hidden + residual if residual is not None else hidden
        outgoing_list = [total]
        for key in out_ch.carried_keys[1:]:
            outgoing_list.append(tensors[key])
        outgoing = tuple(x if x._base is None else x.clone() for x in outgoing_list)
        wrong = {
            key: tuple(x.shape)
            for key, x in zip(out_ch.carried_keys, outgoing)
            if x.shape[0] != rows
        }
        if wrong:
            raise RuntimeError(
                f"LoopPPBuffered rank {self.rank} pass {pass_idx} expected "
                f"{rows} rows, got {wrong}"
            )
        _flush(outgoing)
        staged = out_ch.link.stage(outgoing)
        fence = _fence()
        if in_ch is not None:
            self._enqueue_fence_release(in_ch, fence)
        out_ch.transfers += 1
        out_ch.enqueue(out_ch.transfers, staged, fence)

    def hbm_reserve_bytes(self, zero_residual_rows: int) -> int:
        hop_templates = {
            p: dict(zip(ch.carried_keys, ch.specs)) for p, ch in self._outbound.items()
        }
        return loop_pp_hbm_reserve_bytes(
            self.max_rows,
            hop_templates,
            self.hidden_spec,
            self.depth,
            zero_residual_rows,
        )

    def close(self) -> None:
        for ch in self._outbound.values():
            ch.close()
        with self._flag_cv:
            self._fence_closing = True
            self._flag_cv.notify_all()
        if self._fence_thread is not None:
            self._fence_thread.join()
            self._fence_thread = None
        for ch in self._inbound.values():
            ch.link.close()
        self._raise_if_failed()
