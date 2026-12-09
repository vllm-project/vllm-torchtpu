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
"""One bounded, tagged device-to-device window of whole KV pages."""

from collections import defaultdict
from math import prod
from typing import Any

import torch


class IciPageMover:
    """Only private staging tensors are exposed to the peer process group."""

    def __init__(self, pools: list[torch.Tensor], group: Any):
        self.pools = pools
        self.chunk = 16
        self.device = pools[0].device
        if self.device.type == "cpu":
            self._send, self._recv = group.send, group.recv
        else:
            self._send, self._recv = group.experimental_send, group.experimental_recv
        self.groups: dict[torch.dtype, list[torch.Tensor]] = defaultdict(list)
        for pool in pools:
            self.groups[pool.dtype].append(pool)
        self.widths = {
            dtype: sum(prod(p.shape[1:]) for p in group)
            for dtype, group in self.groups.items()
        }

    def _buffers(self) -> list[torch.Tensor]:
        return [
            torch.empty(self.chunk * width, dtype=dtype, device=self.device)
            for dtype, width in self.widths.items()
        ]

    def receive(self, peer: int) -> tuple[list, list[torch.Tensor]]:
        buffers = self._buffers()
        works = [self._recv([buf], peer, i) for i, buf in enumerate(buffers)]
        return works, buffers

    def send(self, peer: int, blocks: tuple[int, ...]) -> None:
        # A refusal still drains every posted receive without reading live KV.
        if blocks:
            padded = blocks + (blocks[-1],) * (self.chunk - len(blocks))
            index = torch.tensor(
                padded,
                device=self.device,
            )
            buffers = [
                torch.cat([p.index_select(0, index).reshape(-1) for p in pools])
                for pools in self.groups.values()
            ]
        else:
            buffers = [buf.zero_() for buf in self._buffers()]
        works = [self._send([buf], peer, i) for i, buf in enumerate(buffers)]
        for work in works:
            work.wait()

    def scatter(self, buffers: list[torch.Tensor], blocks: list[int]) -> None:
        values, targets = [], []
        for pools, buffer in zip(self.groups.values(), buffers, strict=True):
            offsets = [self.chunk * prod(p.shape[1:]) for p in pools]
            for pool, wire in zip(pools, buffer.split(offsets), strict=True):
                values.append(wire.reshape(self.chunk, *pool.shape[1:]))
                targets.append(pool)
        if self.device.type == "cpu":
            rows = torch.tensor(blocks)
            for pool, value in zip(targets, values, strict=True):
                pool.index_copy_(0, rows, value[: len(blocks)])
            return

        from vllm_torchtpu.kernels.partial_kv_update import pallas_index_copy_
        from vllm_torchtpu.utils import synchronize_tensors

        # A pending forward that still reads a pool prevents its donation.
        synchronize_tensors(targets, wait=True)
        # The producer repeats the last row to keep the final chunk fixed-size.
        rows = torch.tensor(
            blocks + [blocks[-1]] * (self.chunk - len(blocks)),
            dtype=torch.int32,
            device=self.device,
        )
        for pool, value in zip(targets, values, strict=True):
            pallas_index_copy_(pool, rows, value.contiguous())
        synchronize_tensors(targets, wait=True)
