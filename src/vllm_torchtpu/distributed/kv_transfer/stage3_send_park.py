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
"""Event-gated Stage-3 send registration on a pipeline producer.

With ``additional_config["tpu_stage3_park_send_registration"]``, the producer
enqueues the finishing step's KV materialization without waiting, records an
event behind it, and parks that step's registration. The next
``process_send_load`` synchronizes the event and registers the step before
handling its own metadata, so Raiden never reads a source before its writes
complete.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable
from typing import Any

from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)


@dataclasses.dataclass
class ParkedSends:
    """One step's send registration and the event that gates it."""

    metadata: TPUConnectorMetadata
    event: Any
    finished_req_ids: set[str] = dataclasses.field(default_factory=set)

    def note_finished(self, finished_req_ids: Iterable[str]) -> None:
        """Defer the scheduler's finish of a parked send until registration."""
        self.finished_req_ids.update(
            req_id
            for req_id in finished_req_ids
            if req_id in self.metadata.reqs_to_send
        )

    def register(
        self,
        register: Callable[[TPUConnectorMetadata], None],
        arm_finished: Callable[[str], None],
    ) -> None:
        """Wait for the event, register the sends, then apply deferred finishes."""
        self.event.synchronize()
        register(self.metadata)
        for req_id in sorted(self.finished_req_ids):
            arm_finished(req_id)
