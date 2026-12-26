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
"""Protocol for Stage-3 producer pending-send backpressure signals."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Stage3SendBackpressureProbe(Protocol):
    """Connector-side backlog of Stage-3 sends still pinning producer HBM."""

    @property
    def stage3_send_backpressure_supported(self) -> bool:
        """True when this connector actively reports Stage-3 pending_send
        backpressure (unsliced packed Stage-3 producer with early source
        release)."""
        ...

    def stage3_pending_send_pages(self) -> int:
        """Pages queued in worker Stage-3 ``pending_sends`` awaiting staging
        rows (still pinning source HBM blocks). Return 0 when inactive."""
        ...
