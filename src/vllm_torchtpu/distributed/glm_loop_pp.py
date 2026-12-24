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
"""GLM Loop hand-off on one PP4 column of a single TPU host."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor

import torch
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.distributed.pp_buffered import IciLink
from vllm_torchtpu.distributed.pp_slices import in_slice_pipeline_group
from vllm_torchtpu.utils import fresh_buffer, synchronize_tensors

_ROUTE = (0, 1, 2, 1, 2, 3)
_FIELDS = ((), ("boundary_topk",), (), ("cycle_input", "beta"), ())


class GlmLoopHandoff:
    """Run two visits on each middle stage before advancing the chunk.

    At depth two, the current chunk can finish computing and sending while
    the runner prepares the next known input. Only start_forward hands that
    input to the model, after the previous owner releases its index tables.
    The two exchanges inside a chunk always stay synchronous.
    """

    def __init__(
        self,
        device: torch.device,
        max_rows: int,
        width: int,
        topk: int,
        dtype: torch.dtype,
        depth: int = 1,
    ):
        if depth not in (1, 2):
            raise ValueError("GLM Loop hand-off depth must be 1 or 2")
        column = in_slice_pipeline_group()
        self.stage = int(column.rank_in_group)
        self.max_rows = max_rows
        if len(column.ranks) != 4:
            raise ValueError("GLM Loop needs a four-stage column on one host")
        hidden = ((width,), dtype)
        sizes = {
            "boundary_topk": ((topk,), torch.int32),
            "cycle_input": hidden,
            "beta": ((), dtype),
        }
        self.links = {}
        for hop, fields in enumerate(_FIELDS):
            src, dst = _ROUTE[hop : hop + 2]
            if self.stage in (src, dst):
                peer = dst if self.stage == src else src
                specs = (hidden, *(sizes[k] for k in fields))
                self.links[hop] = IciLink(int(column.ranks[peer]), specs, device)
        self.rows = 0
        self.generation = 0
        self.exchanged = False
        # Warmup and stage zero run directly, without announcing a step.
        self._plan: deque[int] | None = None
        self._posted: tuple[torch.Tensor, ...] | None = None
        self._sender = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="glm-loop-send")
            if depth == 2
            else None
        )
        self._tail: Future[None] | None = None
        self._closed = False

    def drain(self) -> None:
        """Wait for the last device fence and send, including on idle DP steps."""
        if self._tail is not None:
            self._tail.result()
            self._tail = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.drain()
            if self.rows or self._plan:
                raise RuntimeError("GLM Loop closed with an unfinished step")
        finally:
            if self._sender is not None:
                self._sender.shutdown()
            for link in self.links.values():
                link.close()

    def begin_step(self, rows: list[int]) -> None:
        if (
            self._closed
            or self.rows
            or self._plan
            or any(not 0 < n <= self.max_rows for n in rows)
        ):
            raise RuntimeError("Invalid GLM Loop step or unfinished chunk")
        if self._tail is not None and self._tail.done():
            self.drain()
        self._plan = deque(rows)
        self._post_next()

    def _post_next(self) -> None:
        # Stage 2 has the most simultaneous receives: three on the return
        # visit and two on the next input, below the seven-flag PP limit.
        if self._sender is not None and self.stage and self._plan:
            hop = (0, 0, 1, 4)[self.stage]
            self._posted = self.links[hop].receive(
                self._tag(hop, ahead=1), self._plan[0]
            )

    def _tag(self, hop: int, *, ahead: int = 0) -> int:
        # IciLink multiplies the transfer by the number of tensors. Reserve
        # six tags per hop (LCM of 1, 2, 3) so both 1 -> 2 packets are unique.
        stride = 6 // len(self.links[hop].specs)
        generation = (self.generation + ahead) % (1 << 24)
        return (generation * len(_FIELDS) + hop) * stride

    def _queue_tail(
        self, link: IciLink | None, tag: int, packet: tuple[torch.Tensor, ...]
    ) -> None:
        # Flush the graph on the runner thread. Capture the tag and packet
        # before the runner advances to another generation.
        assert self._sender is not None and self._tail is None
        synchronize_tensors(list(packet), wait=False)
        fence = torch.tpu.Event()
        fence.record()

        def finish() -> None:
            fence.synchronize()
            if link is not None:
                link.send(tag, packet)

        self._tail = self._sender.submit(finish)

    def _send(self, hop: int, tensors: dict[str, torch.Tensor]) -> None:
        summed = tensors["hidden_states"] + tensors["residual"]
        # TPU can tile a compiled [rows, 1] gate in the opposite order
        # from an irecv allocation. Materialize a vector on both ends.
        packet = (
            summed,
            *(
                fresh_buffer(tensors[k].squeeze(1)) if k == "beta" else tensors[k]
                for k in _FIELDS[hop]
            ),
        )
        link = self.links[hop]
        for x, (shape, dtype) in zip(packet, link.specs, strict=True):
            if x.shape != (self.rows, *shape) or x.dtype != dtype:
                raise ValueError(f"GLM Loop hop {hop}: unexpected {x.shape} {x.dtype}")
        if self._sender is not None and hop in (0, 3, 4):
            self._queue_tail(link, self._tag(hop), packet)
        else:
            synchronize_tensors(list(packet))
            link.send(self._tag(hop), packet)

    def _receive(self, hop: int) -> dict[str, torch.Tensor]:
        packet, self._posted = self._posted, None
        if packet is None:
            packet = self.links[hop].receive(self._tag(hop), self.rows)
        value, *extras = packet
        return {
            "hidden_states": value,
            "residual": torch.zeros_like(value),
            **dict(zip(_FIELDS[hop], extras, strict=True)),
        }

    def start_forward(self, rows: int) -> IntermediateTensors | None:
        if self._closed or self.rows or not 0 < rows <= self.max_rows:
            raise RuntimeError("Invalid GLM Loop forward or unfinished chunk")
        if self._plan is not None:
            if not self._plan or self._plan[0] != rows:
                raise RuntimeError(f"GLM Loop forward of {rows} rows differs from plan")
            self._plan.popleft()
        self.drain()
        self.rows = rows
        self.generation += 1
        self.exchanged = False
        if self.stage == 0:
            return None
        inputs = self._receive((0, 0, 1, 4)[self.stage])
        if self.stage == 2:
            inputs["topk_indices"] = inputs.pop("boundary_topk")
        return IntermediateTensors(inputs)

    def exchange(self, first: IntermediateTensors) -> IntermediateTensors:
        """Deliver the first cycle's result and open the return visit."""
        if self._closed or self.stage not in (1, 2) or not self.rows or self.exchanged:
            raise RuntimeError("Unexpected GLM Loop cycle transition")
        self._send(self.stage, first.tensors)
        inputs = self._receive(self.stage + 1)
        if self.stage == 1:
            inputs.update(cycle_input=first["cycle_input"], beta=first["beta"])
        self.exchanged = True
        return IntermediateTensors(inputs)

    def end_forward(
        self,
        tensors: dict[str, torch.Tensor] | None,
        rows: int,
        *,
        output: torch.Tensor | None = None,
    ) -> None:
        if (
            self._closed
            or not self.rows
            or self.rows != rows
            or self.exchanged != (self.stage in (1, 2))
        ):
            raise RuntimeError("Incomplete GLM Loop chunk")
        if self.stage != 3:
            assert tensors is not None
            self._send((0, 3, 4)[self.stage], tensors)
        elif self._sender is not None:
            if output is None or output.shape[0] != rows:
                raise RuntimeError(
                    "GLM Loop needs the final output for its receive fence"
                )
            self._queue_tail(None, 0, (output,))
        self.rows = 0
        self._post_next()
