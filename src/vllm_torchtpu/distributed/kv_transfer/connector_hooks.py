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
"""Interfaces of the scheduler-side hooks the TPU KV connectors add to
vLLM's connector API.

The pipeline chunk scheduler and the TPU multi-connector both find a
connector's hook with ``isinstance`` on these runtime-checkable Protocols, so
the two see the same hooks.
"""

from typing import Any, Protocol, runtime_checkable

from vllm.v1.outputs import KVConnectorOutput


@runtime_checkable
class TransferPoller(Protocol):
    """A KV connector whose finished async transfers the scheduler can poll at
    the start of a step (the TPU multi-connector and the Raiden offloading
    connector). The poll returns them as a step's output reports them, or
    None; ``idle`` says that no request is running."""

    def poll_and_complete_transfers(self, idle: bool) -> KVConnectorOutput | None: ...


@runtime_checkable
class DivergentHitResolver(Protocol):
    """A KV connector that decides how much of a diverged local hybrid hit to
    keep: None keeps the reconciled hit, otherwise the number of local tokens
    to keep (the TPU multi-connector and the Raiden offloading
    connector)."""

    def resolve_divergent_local_hit_tokens(
        self, request: Any, num_local: int, num_reconciled: int, block_size: int
    ) -> int | None: ...


@runtime_checkable
class ExternalHitEstimator(Protocol):
    """A KV connector that estimates how many prompt tokens past a request's
    local hit a lookup would load from its external tier (the Raiden
    offloading connector and the TPU multi-connector)."""

    def estimate_external_hit_tokens(
        self, request: Any, num_local_tokens: int
    ) -> int: ...
