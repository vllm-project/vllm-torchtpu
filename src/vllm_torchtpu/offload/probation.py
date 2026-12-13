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
"""First-turn probation in the host tier.

``VLLM_TPU_OFFLOAD_TIER_FIRST_TURN_PROBATION``, on top of
``VLLM_TPU_OFFLOAD_TIER_DEMOTE_SUPERSEDED`` (its per-class demotion queue).

Most conversations that send one request never send another, while a
conversation past its first turn returns with a flat few-percent chance of
ending per turn. The victim tier keeps a never-returning chain for its whole
retention horizon, while live chains leave it on their exclusive restore, so
dead first-turn chains crowd out live ones. With the flag, the blocks of a
first-turn request are demoted once the tier holds them: they answer lookups,
but each class evicts them before any live entry.

A request is a first turn when its prompt extends no whole prompt the engine
finished before: a bounded "ghost" set of every finished request's hashes
marks each request's last one, and a continuation's known prefix runs through
its previous turn's last hash, while a new conversation that shares only a
system prompt leaves another chain partway. Only a first turn's blocks past
the known prefix go on probation.
The ghost set, not the lookup's hit, decides: a returning conversation whose
prefix the tier lost has a zero hit too, and demoting its recomputed chain
would lose it again. A later request that extends the chain takes its hashes
out of probation, so they are not demoted again; a tier copy already demoted
stays so until it is restored or stored afresh.

This module imports nothing from vLLM: the connector hands over block hashes,
offload keys and the tier's holds/demote calls.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence

# Most finished-chain hashes remembered (~150 B each, ~150 MB: about an hour
# of c212 requests).
GHOST_CAP = 1 << 20
# Most probation hashes remembered.
PROBATION_CAP = 1 << 18
# Passes a stored key may wait for its store to land before it is dropped.
PENDING_PASSES = 64
COUNTERS = ("probation_first_turns", "probation_returns", "probation_demoted")


class FirstTurnProbation:
    """Scheduler-side: ghost set, probation hashes, keys waiting to land."""

    def __init__(
        self,
        holds: Callable[[bytes], bool],
        demote: Callable[[list], int],
        ghost_cap: int = GHOST_CAP,
        probation_cap: int = PROBATION_CAP,
    ):
        self._holds = holds
        self._demote = demote
        self._ghost_cap = int(ghost_cap)
        self._probation_cap = int(probation_cap)
        # hash -> whether it ended a finished request's prompt
        self._ghost: OrderedDict[bytes, bool] = OrderedDict()
        self._probation: OrderedDict[bytes, None] = OrderedDict()
        # key -> pass it was stored at
        self._pending: OrderedDict[bytes, int] = OrderedDict()
        self._pass = 0
        self.counts = dict.fromkeys(COUNTERS, 0)

    @staticmethod
    def _trim(mapping: OrderedDict, cap: int) -> None:
        while len(mapping) > cap:
            mapping.popitem(last=False)

    def on_finished(self, block_hashes: Sequence[bytes]) -> bool:
        """Classifies a finished request; returns whether it is a first turn."""
        hashes = [bytes(h) for h in block_hashes]
        if not hashes:
            return False
        known = 0
        while known < len(hashes) and hashes[known] in self._ghost:
            known += 1
        first = not any(self._ghost[h] for h in hashes[:known])
        last = len(hashes) - 1
        for i, h in enumerate(hashes):
            self._ghost[h] = self._ghost.get(h, False) or i == last
            self._ghost.move_to_end(h)
            if first and i >= known:
                # A prefix other chains share (a system prompt) stays live.
                self._probation[h] = None
                self._probation.move_to_end(h)
            else:
                self._probation.pop(h, None)
        self._trim(self._ghost, self._ghost_cap)
        self._trim(self._probation, self._probation_cap)
        self.counts["probation_first_turns" if first else "probation_returns"] += 1
        return first

    def on_stored(self, keys: Iterable[bytes]) -> None:
        """Keys of a victim store just submitted: those of probation chains
        wait for their store to land, then are demoted (``flush``)."""
        for key in keys:
            key = bytes(key)
            if key[:-4] in self._probation:
                self._pending[key] = self._pass

    def flush(self) -> int:
        """Once per schedule pass: demotes the waiting keys the tier holds;
        drops those waiting longer than ``PENDING_PASSES``. Returns keys
        demoted."""
        self._pass += 1
        landed, stale = [], []
        for key, stored_at in self._pending.items():
            if key[:-4] not in self._probation:
                stale.append(key)  # a later turn took its chain out
            elif self._holds(key):
                landed.append(key)
            elif self._pass - stored_at > PENDING_PASSES:
                stale.append(key)
        for key in landed + stale:
            del self._pending[key]
        demoted = self._demote(landed) if landed else 0
        self.counts["probation_demoted"] += demoted
        return demoted

    def telemetry(self) -> str:
        counts = ",".join(f"{k}:{v}" for k, v in self.counts.items())
        return (
            f"probation=ghost:{len(self._ghost)},hashes:{len(self._probation)},"
            f"pending:{len(self._pending)},{counts}"
        )
