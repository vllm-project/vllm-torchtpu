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
"""A bounded pool of reusable host buffers.

A copy between host and device that does not block the caller reads or
writes its host buffer until the device has run it, so the buffer cannot be
freed or refilled before then. A user of the pool takes a buffer, starts the
copy, and gives the buffer back once it knows the copy is done, for example
once a fence recorded after the copy has completed; a later copy of the same
key takes it again instead of allocating, which matters most for pinned
memory, whose allocation is slow.
"""

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable

import torch


class HostBufferPool:
    """Free host buffers kept by key, such as a buffer's shape and dtype.

    ``take`` hands out a free buffer of a key, or a new one from ``make``;
    ``give_back`` keeps a buffer for a later ``take`` of its key. At most
    ``max_free`` buffers stay free, over every key: giving back one more
    drops the buffer that has been free the longest. Buffers that are taken
    count against nothing; the user bounds those. Safe to share between
    threads.
    """

    def __init__(self, max_free: int):
        if max_free < 0:
            raise ValueError(f"max_free must be at least 0, got {max_free}")
        self.max_free = max_free
        self._lock = threading.Lock()
        # Free buffers by their id, the one free the longest first.
        self._free: OrderedDict[int, tuple[Hashable, torch.Tensor]] = OrderedDict()
        # The ids of the free buffers of each key.
        self._ids_of: dict[Hashable, list[int]] = {}

    def take(self, key: Hashable, make: Callable[[], torch.Tensor]) -> torch.Tensor:
        """A free buffer of ``key``, or ``make()`` when there is none."""
        with self._lock:
            ids = self._ids_of.get(key)
            if ids:
                buffer_id = ids.pop()
                if not ids:
                    del self._ids_of[key]
                return self._free.pop(buffer_id)[1]
        return make()

    def give_back(self, key: Hashable, buffer: torch.Tensor) -> None:
        """Keeps ``buffer``, which no copy uses any longer, for a later take
        of ``key``."""
        with self._lock:
            self._free[id(buffer)] = (key, buffer)
            self._ids_of.setdefault(key, []).append(id(buffer))
            while len(self._free) > self.max_free:
                buffer_id, (old_key, _) = self._free.popitem(last=False)
                ids = self._ids_of[old_key]
                ids.remove(buffer_id)
                if not ids:
                    del self._ids_of[old_key]

    @property
    def free(self) -> int:
        """The buffers free now, over every key."""
        with self._lock:
            return len(self._free)
