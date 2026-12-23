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
"""Scan-resistant Segmented LRU (SLRU) controller for Raiden host stores.

Raiden's C++ ``KVCacheStore`` maintains a single host-DRAM LRU list. Calling
``lookup(..., pin_found=True)`` followed by ``release()`` moves a local entry
to the MRU head of that LRU without transferring bytes (``Δpin == 0``).

``SlruTracker`` layers a two-segment SLRU (``probation`` / ``protected``) over
that single LRU:

* Newly stored keys enter ``probation``.
* Reused keys (landed local load or local host-resident re-hit in
  ``prepare_store`` on subsequent turns) are promoted into ``protected``. When
  ``protected`` exceeds ``protected_cap``, its least recently accessed key is
  demoted back to ``probation`` (keeping its current position in the shadow
  LRU order so it can age out naturally).
* Before a store batch calls ``KVCacheStore.insert()`` when the host tier is
  near capacity, ``rescue_candidates()`` scans the LRU tail of the shadow order
  and returns any ``protected`` keys sitting ahead of the ``probation`` victims
  that would otherwise be evicted. The manager moves only those entries to the
  MRU head via pin-balanced ``lookup`` + ``release`` (``Δpin == 0``), leaving
  cold one-shot ``probation`` entries at the tail to be evicted instead.
* ``rescue`` deliberately preserves each key's true recency inside
  ``protected`` (it is not a cache hit), so genuinely stale entries are still
  the first ones demoted when hotter keys are promoted.

Pure Python stdlib (no ``torch`` / ``vllm`` dependency). All synchronization is
owned by the caller (``RaidenOffloadingManager._eviction_lock``). Never call
into C++ ``KVCacheStore`` while holding the lock.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

EVICT_POLICIES: tuple[str, ...] = ("lru", "slru")


def normalize_evict_policy(value: str | None) -> str:
    """Validate and normalize ``VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY``."""
    cleaned = (value or "").strip().lower()
    if cleaned == "":
        return "lru"
    if cleaned not in EVICT_POLICIES:
        raise ValueError(
            f"VLLM_TPU_OFFLOAD_TIER_EVICT_POLICY={value!r}: expected one of "
            f"{('',) + EVICT_POLICIES}"
        )
    return cleaned


def validate_probation_frac(frac: float) -> float:
    """Validate ``VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC`` in ``(0, 1)``."""
    val = float(frac)
    if not (0.0 < val < 1.0):
        raise ValueError(
            "VLLM_TPU_OFFLOAD_TIER_SLRU_PROBATION_FRAC must be strictly "
            f"between 0 and 1, got {frac!r}"
        )
    return val


@dataclass(frozen=True)
class SlruStats:
    """Point-in-time SLRU counters for diagnostics and telemetry."""

    probation: int
    protected: int
    protected_cap: int
    tracked: int
    promotes: int
    demotes: int
    rescues: int
    pruned: int


class SlruTracker:
    """Two-segment (probation / protected) shadow tracker over a single LRU."""

    def __init__(
        self,
        capacity: int,
        probation_frac: float = 0.30,
    ) -> None:
        if capacity < 0:
            raise ValueError(f"SLRU capacity must be >= 0, got {capacity}")
        self.capacity = int(capacity)
        self.probation_frac = validate_probation_frac(probation_frac)
        min_probation = max(1, int(round(self.capacity * self.probation_frac)))
        self.protected_cap = max(0, self.capacity - min_probation)

        # Ordered oldest -> newest matching the physical C++ LRU order.
        self._lru: OrderedDict[Any, None] = OrderedDict()
        # Probation entries (oldest -> newest).
        self._probation: OrderedDict[Any, None] = OrderedDict()
        # Ordered oldest real access -> newest real access (size <= protected_cap).
        self._protected: OrderedDict[Any, None] = OrderedDict()
        # Probation keys that were previously promoted into protected and later
        # demoted by protected-segment capacity pressure (proven multi-turn reuse).
        self._demoted: set[Any] = set()

        self.promotes = 0
        self.demotes = 0
        self.rescues = 0
        self.pruned = 0

    @property
    def tracked_count(self) -> int:
        return len(self._lru)

    def contains(self, key: Any) -> bool:
        return key in self._lru

    def is_protected(self, key: Any) -> bool:
        return key in self._protected

    def is_demoted(self, key: Any) -> bool:
        return key in self._demoted

    def _trim_overflow(self) -> None:
        """Bound shadow size when the store lacks an eviction callback."""
        limit = max(self.capacity * 2, self.capacity + 64)
        while len(self._lru) > limit:
            oldest, _ = self._lru.popitem(last=False)
            self._probation.pop(oldest, None)
            self._protected.pop(oldest, None)
            self._demoted.discard(oldest)
            self.pruned += 1

    def record_insert(self, key: Any) -> None:
        """Record a newly stored key entering probation (or refreshing MRU)."""
        if self.capacity == 0:
            return
        if key in self._protected:
            self._lru[key] = None
            self._lru.move_to_end(key)
            return
        if key in self._probation:
            self._probation.move_to_end(key)
            self._lru[key] = None
            self._lru.move_to_end(key)
            return
        self._probation[key] = None
        self._lru[key] = None
        self._trim_overflow()

    def record_hit(self, key: Any) -> bool:
        """Record a reuse hit (landed local load or resident re-hit).

        Returns True if the key transitioned from probation (or untracked) into
        the protected segment.
        """
        if self.capacity == 0:
            return False
        if key in self._protected:
            self._protected.move_to_end(key)
            self._lru[key] = None
            self._lru.move_to_end(key)
            return False
        if self.protected_cap > 0:
            self._probation.pop(key, None)
            self._demoted.discard(key)
            self._protected[key] = None
            self._protected.move_to_end(key)
            self.promotes += 1
            while len(self._protected) > self.protected_cap:
                demoted, _ = self._protected.popitem(last=False)
                # Keep demoted entry in place inside self._lru so its physical
                # position continues drifting toward the eviction tail.
                self._probation[demoted] = None
                self._demoted.add(demoted)
                self.demotes += 1
            self._lru[key] = None
            self._lru.move_to_end(key)
            self._trim_overflow()
            return True
        self._probation[key] = None
        self._probation.move_to_end(key)
        self._lru[key] = None
        self._lru.move_to_end(key)
        self._trim_overflow()
        return False

    def promote_if_present(self, key: Any) -> bool:
        """Promote a still-tracked key into ``protected`` without moving ``_lru``.

        Used when an asynchronous store completes without a physical C++ MRU
        refresh: leaving ``self._lru`` untouched keeps shadow LRU positions
        aligned with C++ ``KVCacheStore``, and skipping keys absent from
        ``self._lru`` avoids resurrecting entries evicted before completion.
        Returns True if ``key`` transitioned from probation into protected.
        """
        if self.capacity == 0 or key not in self._lru:
            return False
        if key in self._protected:
            self._protected.move_to_end(key)
            return False
        if self.protected_cap <= 0:
            return False
        self._probation.pop(key, None)
        self._demoted.discard(key)
        self._protected[key] = None
        self._protected.move_to_end(key)
        self.promotes += 1
        while len(self._protected) > self.protected_cap:
            demoted, _ = self._protected.popitem(last=False)
            # Keep demoted entry in place inside self._lru so its physical
            # position continues drifting toward the eviction tail.
            self._probation[demoted] = None
            self._demoted.add(demoted)
            self.demotes += 1
        return True

    def demote_to_probation(self, key: Any, *, mark_demoted: bool = False) -> bool:
        """Demote a protected key back to probation without moving ``_lru``.

        Used by lazy-exclusive restore so an HBM-resident duplicate is no longer
        rescued ahead of unique DRAM entries; ``mark_demoted=False`` keeps it
        out of peer-spill demoted sets because HBM already holds its copy.
        """
        if key not in self._protected:
            return False
        self._protected.pop(key, None)
        self._probation[key] = None
        if mark_demoted:
            self._demoted.add(key)
        else:
            self._demoted.discard(key)
        self.demotes += 1
        return True

    def record_lru_refresh(self, key: Any) -> None:
        """Mirror a C++ ``release()`` that moved an entry to MRU without a real hit."""
        if key in self._lru:
            self._lru.move_to_end(key)

    def on_evict(self, key: Any) -> None:
        """Remove a key reported evicted by ``KVCacheStore``."""
        self._protected.pop(key, None)
        self._probation.pop(key, None)
        self._demoted.discard(key)
        self._lru.pop(key, None)

    def mark_missing(self, key: Any) -> None:
        """Drop a key observed missing during a rescue probe."""
        if key in self._lru or key in self._protected or key in self._probation:
            self.pruned += 1
        self.on_evict(key)

    def mark_rescued(self, key: Any) -> None:
        """Record that ``key`` was moved to C++ MRU via a pin-balanced touch.

        Does NOT update ``_protected`` recency order so stale protected keys
        remain first in line for demotion when newer keys are promoted.
        """
        if key in self._lru:
            self._lru.move_to_end(key)
        self.rescues += 1

    def rescue_candidates(
        self,
        needed: int,
        *,
        exclude: Iterable[Any] = (),
        max_rescues: int | None = None,
    ) -> list[Any]:
        """Return protected keys sitting at the LRU tail ahead of ``needed``
        evictable probation victims.

        Returns an empty list while the store still has headroom below
        ``capacity`` or when no evictable probation victim exists (so rescuing
        would leave the relative eviction order unchanged).
        """
        if needed <= 0 or self.protected_cap <= 0 or not self._protected:
            return []
        deficit = len(self._lru) + needed - self.capacity
        if deficit <= 0:
            return []
        excluded = exclude if isinstance(exclude, (set, frozenset)) else set(exclude)
        if not any(k not in excluded for k in self._probation):
            return []
        rescue: list[Any] = []
        victims_seen = 0
        for key in self._lru:
            if victims_seen >= deficit:
                break
            if key in excluded:
                continue
            if key in self._protected:
                if max_rescues is not None and len(rescue) >= max_rescues:
                    break
                rescue.append(key)
            else:
                victims_seen += 1
        return rescue

    def tail_spill_candidates(
        self,
        max_count: int,
        *,
        exclude: Iterable[Any] = (),
        demoted_only: bool = False,
    ) -> list[Any]:
        """Return up to ``max_count`` oldest non-protected probation keys in
        physical C++ LRU order for remote spillover before local eviction.

        When ``demoted_only=True``, restricts candidates to keys previously
        promoted into ``protected`` and later demoted by capacity pressure,
        avoiding polluting peer DRAM with one-shot cold probation blocks.
        """
        if max_count <= 0 or not self._probation:
            return []
        if demoted_only and not self._demoted:
            return []
        excluded = exclude if isinstance(exclude, (set, frozenset)) else set(exclude)
        out: list[Any] = []
        for key in self._lru:
            if key in excluded or key in self._protected:
                continue
            if demoted_only and key not in self._demoted:
                continue
            out.append(key)
            if len(out) >= max_count:
                break
        return out

    def stats(self) -> SlruStats:
        return SlruStats(
            probation=len(self._probation),
            protected=len(self._protected),
            protected_cap=self.protected_cap,
            tracked=len(self._lru),
            promotes=self.promotes,
            demotes=self.demotes,
            rescues=self.rescues,
            pruned=self.pruned,
        )
