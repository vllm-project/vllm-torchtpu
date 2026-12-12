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
"""The interface of one direction of a hop between two pipeline stages.

``pp_buffered`` hands a forward's outputs to the next stage through a link
per direction of each hop; its ``IciLink`` moves them over ICI inside one
torch.distributed world, ``pp_dcn_link.DcnLink`` over TCP between slices.
"""

from abc import ABC, abstractmethod

import torch


class HopLink(ABC):
    """One direction of a hop between the same column of two adjacent
    stages. One end receives and the other stages and sends; ``transfer``
    numbers a transfer alike on both ends, and each transfer carries the
    tensors of ``specs``, the row shape and dtype of each, at a row count
    the receive names."""

    @abstractmethod
    def receive(self, transfer: int, rows: int) -> tuple[torch.Tensor, ...]:
        """Returns the tensors a forward reads for one transfer of ``rows``
        rows; the device runs a reader of a tensor once its data is there."""

    @abstractmethod
    def stage(self, tensors: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Takes a forward's outputs right behind the forward on the device,
        before its fence is recorded, and returns what ``send`` hands on."""

    @abstractmethod
    def send(self, transfer: int, staged: tuple[torch.Tensor, ...]) -> None:
        """Hands on what ``stage`` returned for one transfer, once the fence
        recorded after ``stage`` has completed."""

    @abstractmethod
    def landed(self, transfer: int) -> None:
        """Called once the forwards that read the receives of every transfer
        up to ``transfer`` have completed on the device."""

    @abstractmethod
    def close(self) -> None:
        """Ends the link; a receive in progress on another thread returns or
        raises."""

    @property
    @abstractmethod
    def self_test_hint(self) -> str:
        """What a failed hand-off self-test over this link points at, or an
        empty string."""
