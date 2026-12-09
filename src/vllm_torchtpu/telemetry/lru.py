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
"""Bounded LRU map built on vLLM's LRUCache."""

import itertools
from collections.abc import Callable, Hashable, Reversible

from vllm.utils.cache import LRUCache


class _EvictionCapturingLRUCache[K: Hashable, V](LRUCache[K, V]):
    """LRUCache subclass that records entries evicted during `put()`."""

    def __init__(
        self,
        capacity: float,
        getsizeof: Callable[[V], float] | None = None,
    ) -> None:
        super().__init__(capacity, getsizeof)
        self._capture_evictions = False
        self._evicted: list[tuple[K, V]] = []

    def _on_remove(self, key: K, value: V | None) -> None:
        if self._capture_evictions and value is not None:
            self._evicted.append((key, value))


class BoundedLRU[K: Hashable, V]:
    """Fixed-capacity LRU mapping backed by `vllm.utils.cache.LRUCache`."""

    def __init__(
        self,
        maxsize: float,
        *,
        getsizeof: Callable[[V], float] | None = None,
    ) -> None:
        if maxsize <= 0:
            raise ValueError(f"maxsize must be > 0, got {maxsize}")
        self.maxsize = maxsize
        self._cache: _EvictionCapturingLRUCache[K, V] = _EvictionCapturingLRUCache(
            maxsize, getsizeof=getsizeof
        )

    @property
    def currsize(self) -> float:
        return self._cache.currsize

    def get(self, key: K) -> V | None:
        return self._cache.get(key)

    def peek(self, key: K) -> V | None:
        return self._cache.cache.get(key)

    def put(self, key: K, value: V) -> tuple[K, V] | None:
        """Insert or update `key`, returning the last evicted `(key, value)` pair."""
        self._cache._evicted.clear()
        self._cache._capture_evictions = True
        try:
            self._cache.put(key, value)
        finally:
            self._cache._capture_evictions = False
        return self._cache._evicted[-1] if self._cache._evicted else None

    def pop(self, key: K) -> V | None:
        return self._cache.pop(key, None)

    def pop_oldest(self) -> tuple[K, V] | None:
        """Pop and return the least-recently-used `(key, value)` pair, if any."""
        if not self._cache:
            return None
        return self._cache.popitem()

    def clear(self) -> None:
        self._cache.clear()

    def items(self) -> list[tuple[K, V]]:
        return list(self._cache.cache.items())

    def recent_items(self, limit: int = 0) -> list[tuple[K, V]]:
        """Return up to `limit` most recent `(key, value)` pairs (`0` returns all)."""
        if limit <= 0 or limit >= len(self._cache):
            return list(self._cache.cache.items())
        order = self._cache.order
        if isinstance(order, Reversible):
            keys = list(itertools.islice(reversed(order), limit))
            keys.reverse()
            cache = self._cache.cache
            return [(k, cache[k]) for k in keys]
        return list(self._cache.cache.items())[-limit:]

    def __len__(self) -> int:
        return len(self._cache)
