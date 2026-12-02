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
"""The rolled KDA state stream with deferred writes: DMA order per buffer slot."""

import collections
from types import SimpleNamespace

import pytest

from vllm_torchtpu.megakernel.kimi_k3.kernels import decode_megakernel as kernel

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize(
    "period,count,buffers",
    [(2, 2, 4), (3, 2, 4), (2, 1, 3), (4, 1, 3), (4, 0, 3), (6, 1, 3), (8, 1, 3)],
)
def test_deferred_writes_keep_each_slot_ordered(monkeypatch, period, count, buffers):
    """The rolled two-shard schedule with recorded copies: every write starts once,
    before its wait; a slot is refilled only after its last chunk's write was
    waited; deferred writes start after the first shard's last release."""
    monkeypatch.setattr(
        kernel.pl,
        "when",
        lambda condition: lambda body: body() if bool(condition) else None,
    )
    chunks = 2 * period
    buffer = SimpleNamespace(shape=(buffers,), at=collections.defaultdict(int))
    stream = kernel.KdaStateStream(
        None,
        None,
        None,
        None,
        buffer,
        buffer,
        None,
        None,
        chunk=4,
        chunks=chunks,
        deferred_writes=(period, count) if count else None,
    )
    events, occupant = [], {}

    def copy(kind, index):
        def start():
            if kind == "read":
                slot = index % buffers
                if slot in occupant:
                    assert ("write wait", occupant[slot]) in events
                occupant[slot] = index
            else:
                assert ("write start", index) not in events
            events.append((f"{kind} start", index))

        def wait():
            assert (f"{kind} start", index) in events
            assert (f"{kind} wait", index) not in events
            events.append((f"{kind} wait", index))

        return SimpleNamespace(start=start, wait=wait)

    monkeypatch.setattr(stream, "_reads", lambda index: (copy("read", index),))
    monkeypatch.setattr(stream, "_writes", lambda index: (copy("write", index),))
    stream.prime()
    for shard in range(2):
        if shard and count:
            stream.start_deferred_writes(shard * period)
        for local in range(period):
            stream.acquire_rolled(shard * period + local)
            stream.release_rolled(shard * period + local)
        if shard == 0:
            first_shard_done = len(events)
    stream.finish_rolled()

    assert sorted(i for e, i in events if e == "write wait") == list(range(chunks))
    deferred = [
        i for e, i in events[first_shard_done:] if e == "write start" and i < period
    ]
    assert deferred == list(range(period - count, period))
