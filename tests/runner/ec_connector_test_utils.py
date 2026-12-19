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
"""An encoder-cache (EC) connector that records its calls, for tests of how
`TPUModelRunner` drives vLLM's `ActiveECConnector`."""

from unittest.mock import MagicMock, patch

import torch
from vllm.distributed.ec_transfer.ec_connector.base import (
    ECConnectorBase,
    ECConnectorMetadata,
    ECConnectorRole,
)
from vllm.v1.worker.gpu.ec_connector import ActiveECConnector


class RecordingECConnector(ECConnectorBase):
    """A worker-side EC connector that appends each call to `events`.

    Args:
        producer: whether the instance publishes encoder outputs.
        consumer: whether the instance loads encoder outputs.
        held: the encoder outputs a consumer loads into the encoder cache.
        finished: the request ids `get_finished` reports as sent by a
            producer and as received by a consumer.
    """

    def __init__(
        self,
        *,
        producer: bool = False,
        consumer: bool = False,
        held: dict[str, torch.Tensor] | None = None,
        finished: set[str] | None = None,
    ) -> None:
        self._role = ECConnectorRole.WORKER
        self._connector_metadata = None
        self._producer = producer
        self._consumer = consumer
        self._held = held or {}
        self._finished = finished
        self.events: list[str] = []

    @property
    def is_producer(self) -> bool:
        return self._producer

    @property
    def is_consumer(self) -> bool:
        return self._consumer

    def start_save_caches(self, **kwargs) -> None:
        self.events.append("start_save")

    def start_load_caches(
        self, encoder_cache: dict[str, torch.Tensor], **kwargs
    ) -> None:
        self.events.append("start_load")
        encoder_cache.update(self._held)

    def save_caches(
        self, encoder_cache: dict[str, torch.Tensor], mm_hash: str, **kwargs
    ) -> None:
        self.events.append(f"save:{mm_hash}")

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        self.events.append("get_finished")
        return (
            self._finished if self._producer else None,
            self._finished if self._consumer else None,
        )

    def has_cache_item(self, identifier: str) -> bool:
        return identifier in self._held

    def update_state_after_alloc(self, request, index: int) -> None:
        pass

    def build_connector_meta(self, scheduler_output) -> ECConnectorMetadata:
        return ECConnectorMetadata()


def active_ec_connector(
    connector: ECConnectorBase, encoder_cache: dict[str, torch.Tensor]
) -> ActiveECConnector:
    """vLLM's `ActiveECConnector` over `connector` and `encoder_cache`, as
    `TPUModelRunner.__init__` builds it when EC transfer is on."""
    with patch(
        "vllm.v1.worker.gpu.ec_connector.get_ec_transfer", return_value=connector
    ):
        return ActiveECConnector(MagicMock(), encoder_cache)
