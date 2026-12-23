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
"""Side-effect-free probe of the prompt prefix a KV connector holds.

Admission policies (`PrefixAwareScheduler`) rank waiting requests by how much
of their prompt is already cached. A KV connector with its own tier (host
offload) can serve part of that prompt too, but its
`get_num_new_matched_tokens` is a commitment step: it records per-request
lookup state, may pin entries and starts async lookups. A connector that
implements this protocol answers the ranking question without any of that.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from vllm.v1.request import Request


@runtime_checkable
class ExternalPrefixProbe(Protocol):
    """Connector-side estimate of loadable prompt tokens past a local hit."""

    def peek_external_prefix_tokens(
        self, request: Request, num_local_tokens: int
    ) -> int:
        """Tokens past `num_local_tokens` the connector could load for `request`.

        Must not pin, touch (reorder eviction), start transfers or change any
        per-request state. An estimate is fine: callers use it for ordering
        only. Return 0 when unknown.
        """
        ...


@runtime_checkable
class TieredExternalPrefixProbe(ExternalPrefixProbe, Protocol):
    """Optional extension returning ``(local_host_tokens, remote_peer_tokens)``
    separately so schedulers can weight fast local DRAM above slow remote reads."""

    def peek_external_prefix_tokens_by_tier(
        self, request: Request, num_local_tokens: int
    ) -> tuple[int, int]:
        """Return ``(local_external_tokens, remote_external_tokens)`` past
        ``num_local_tokens``. Must be side-effect free and sum to
        ``peek_external_prefix_tokens(request, num_local_tokens)``."""
        ...


@runtime_checkable
class ExternalPrefixEligibility(Protocol):
    """Optional O(1) zero-RPC check for whether an external prefix could exist
    past ``num_local_tokens`` (skips probe budget burn on 100%-HBM hits)."""

    def has_probeable_external_prefix(
        self, request: Request, num_local_tokens: int
    ) -> bool:
        """True if at least one full external chunk remains past
        ``num_local_tokens``."""
        ...


@runtime_checkable
class AsyncExternalPrefixProbe(ExternalPrefixProbe, Protocol):
    """Optional extension declaring whether external prefix loads run
    asynchronously (moving requests to ``WAITING_FOR_REMOTE_KVS`` with 0
    compute tokens on the load-launching step)."""

    @property
    def external_loads_are_async(self) -> bool:
        """True when launching an external load consumes 0 compute tokens."""
        ...


@runtime_checkable
class ExternalErasureTracker(Protocol):
    """Optional connector hook reporting host-tier block hashes erased since
    the previous drain (used by exclusive host tiers to invalidate stale
    cached external-warmth estimates in `PrefixAwareScheduler`)."""

    def take_erased_block_hashes(self) -> set[bytes] | None:
        """Block hashes erased since the last call.

        Returns an empty set when nothing was erased, or ``None`` on tracker
        overflow so the caller drops all cached external-warmth estimates.
        """
        ...
