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
"""The prompts an engine core hashed last, for the next prompt that repeats one.

An agent's next turn is its previous prompt plus a few thousand tokens, and the
DP router sends it to the engine core that served the previous turn. Without
extra keys a prefix-cache block's hash chains only on the token ids up to its
end (core/block_hash_bytes.py), so the blocks a new prompt shares with a
recently hashed one have that prompt's hashes. ``RecentHashedPrompts`` keeps the last
prompts' int32 ids and block hashes, up to ``MAX_TOKENS`` ids, and finds the
one sharing the longest prefix with a new prompt by comparing the ids exactly,
among the prompts that start with the same ``KEY_TOKENS`` ids: one that does
not shares too few to be worth comparing.

It holds no Python lists of ids: the cyclic collector walks every element of
every list it tracks on each full collection, ~7 ns per id.
"""

import threading
from array import array
from collections import OrderedDict

# Ids held, at 4 bytes each; the block hashes (~100 bytes per block) come on
# top, and the newest prompt is held whatever its length.
MAX_TOKENS = 1 << 22

KEY_TOKENS = 1024


class RecentHashedPrompt:
    """A hashed prompt: its ids as int32 and the hashes of its full blocks."""

    __slots__ = ("ids", "hashes", "key")

    def __init__(self, ids: array, hashes: tuple):
        self.ids = ids
        self.hashes = hashes
        self.key = key_of(ids)


def key_of(ids: array) -> bytes:
    return ids[:KEY_TOKENS].tobytes()


def shared_length(a: array, b: array) -> int:
    """The number of leading ids ``a`` and ``b`` agree on.

    Compared in array slices, which keep the GIL: the engine core's busy loop
    takes a released GIL for up to a switch interval (5 ms) before this thread
    gets it back.
    """
    n = min(len(a), len(b))
    lo, step = 0, KEY_TOKENS
    while lo < n:
        hi = min(n, lo + step)
        if a[lo:hi] != b[lo:hi]:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if a[lo:mid] == b[lo:mid]:
                    lo = mid
                else:
                    hi = mid
            return lo
        lo, step = hi, step * 2
    return n


class RecentHashedPrompts:
    """The last hashed prompts of one block hasher (one block size)."""

    def __init__(self, max_tokens: int = MAX_TOKENS):
        self._max_tokens = max_tokens
        self._prompts: OrderedDict[int, RecentHashedPrompt] = OrderedDict()
        self._tokens = 0
        self._lock = threading.Lock()

    def longest(self, ids: array) -> tuple[RecentHashedPrompt | None, int]:
        """The held prompt sharing the most leading ids with ``ids``, and how
        many it shares."""
        key = key_of(ids)
        with self._lock:
            prompts = [p for p in reversed(self._prompts.values()) if p.key == key]
        best, best_shared = None, 0
        for prompt in prompts:
            shared = shared_length(ids, prompt.ids)
            if shared > best_shared:
                best, best_shared = prompt, shared
        return best, best_shared

    def add(
        self, prompt: RecentHashedPrompt, replaces: RecentHashedPrompt | None
    ) -> None:
        """Holds ``prompt``, in place of ``replaces`` (a prompt it repeats whole)."""
        with self._lock:
            if replaces is not None:
                self._pop(id(replaces))
            self._prompts[id(prompt)] = prompt
            self._tokens += len(prompt.ids)
            while len(self._prompts) > 1 and self._tokens > self._max_tokens:
                self._pop(next(iter(self._prompts)))

    def _pop(self, key: int) -> None:
        prompt = self._prompts.pop(key, None)
        if prompt is not None:
            self._tokens -= len(prompt.ids)
