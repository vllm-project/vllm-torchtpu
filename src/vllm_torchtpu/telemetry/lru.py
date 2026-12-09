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

from collections.abc import Hashable
from typing import cast

from vllm.utils.cache import LRUCache


class _EvictionCapturingLRUCache[K: Hashable, V](LRUCache[K, V]):
    """LRUCache subclass that captures all entries evicted during ``put()``."""

    def __init__(self, capacity: int) -> None:
        super().__init__(capacity)
        self._capture_evictions = False
        self._evicted: list[tuple[K, V]] = []

    def _on_remove(self, key: K, value: V | None) -> None:
        if self._capture_evictions and value is not None:
            self._evicted.append((key, value))


class BoundedLRU[K: Hashable, V]:
    """Fixed-capacity LRU mapping backed by ``vllm.utils.cache.LRUCache``."""

    def __init__(self, maxsize: int) -> None:
        if maxsize <= 0:
            raise ValueError(f"maxsize must be > 0, got {maxsize}")
        self.maxsize = maxsize
        self._cache: _EvictionCapturingLRUCache[K, V] = _EvictionCapturingLRUCache(
            maxsize
        )

    def get(self, key: K) -> V | None:
        return self._cache.get(key)

    def peek(self, key: K) -> V | None:
        return self._cache.cache.get(key)

    def put(self, key: K, value: V) -> list[tuple[K, V]]:
        """Insert or update ``key``, returning all evicted ``(key, value)`` pairs."""
        self._cache._evicted.clear()
        self._cache._capture_evictions = True
        try:
            self._cache.put(key, value)
        finally:
            self._cache._capture_evictions = False
        evicted = list(self._cache._evicted)
        self._cache._evicted.clear()
        return evicted

    def pop(self, key: K) -> V | None:
        return self._cache.pop(key, None)

    def pop_oldest(self) -> tuple[K, V] | None:
        """Pop and return the least-recently-used ``(key, value)`` pair, if any."""
        if not self._cache:
            return None
        key, value = self._cache.popitem()
        return cast(K, key), value

    def clear(self) -> None:
        self._cache.clear()

    def __len__(self) -> int:
        return len(self._cache)
