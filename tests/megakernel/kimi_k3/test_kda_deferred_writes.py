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
    "period,count,buffers,read_ahead",
    [
        (2, 2, 4, 2),
        (3, 2, 4, 2),
        (2, 1, 3, 2),
        (4, 1, 3, 2),
        (4, 0, 3, 2),
        (6, 1, 3, 2),
        (8, 1, 3, 2),
        (3, 1, 4, 3),
        (4, 1, 4, 3),
        (4, 1, 5, 4),
        (3, 2, 5, 3),
        (3, 1, 5, 4),
    ],
)
def test_deferred_writes_keep_each_slot_ordered(
    monkeypatch, period, count, buffers, read_ahead
):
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
        read_ahead=read_ahead,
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


@pytest.mark.parametrize("early_prime", [False, True])
@pytest.mark.parametrize(
    "period,count,buffers,read_ahead",
    [
        (2, 1, 3, 2),
        (3, 2, 4, 2),
        (4, 1, 3, 2),
        (2, 2, 4, 2),
        (3, 1, 4, 2),
        (4, 1, 4, 2),
        (3, 1, 4, 3),
        (4, 1, 4, 3),
        (4, 1, 5, 4),
        (3, 2, 5, 3),
        (3, 1, 5, 4),
    ],
)
def test_post_state_buffers_reuse_after_their_writes(
    monkeypatch, period, count, buffers, read_ahead, early_prime
):
    """With separate post-state buffers: each chunk's post-state write starts and
    is waited once, a post-state buffer is handed out again only after its last
    chunk's write was waited, an input buffer is read into only after its last
    chunk's write was waited, and deferred chunks' writes still start after the
    first shard's last release. ``early_prime``: every input buffer primed, as
    the early-primed stream does; ``read_ahead``: chunks each release reads ahead."""
    monkeypatch.setattr(
        kernel.pl,
        "when",
        lambda condition: lambda body: body() if bool(condition) else None,
    )
    chunks, posts = 2 * period, kernel.KDA_POST_STATE_BUFFERS
    buffer = SimpleNamespace(shape=(buffers,), at=collections.defaultdict(int))
    post_buffers = SimpleNamespace(shape=(posts,), at=collections.defaultdict(int))
    stream = kernel.KdaStateStream(
        None,
        None,
        None,
        None,
        buffer,
        buffer,
        None,
        None,
        chunk=8,
        chunks=chunks,
        slots=(),
        sequence_rows=4,
        read_ahead=read_ahead,
        deferred_writes=(period, count),
        post_states=(post_buffers, None),
    )
    events, occupant = [], {}

    def copy(kind, index):
        def start():
            assert (f"{kind} start", index) not in events
            if kind == "read":
                slot = index % buffers
                if slot in occupant:
                    assert ("write wait", occupant[slot]) in events
                occupant[slot] = index
            events.append((f"{kind} start", index))

        def wait():
            assert (f"{kind} start", index) in events
            assert (f"{kind} wait", index) not in events
            events.append((f"{kind} wait", index))

        return SimpleNamespace(start=start, wait=wait)

    monkeypatch.setattr(stream, "_reads", lambda index: (copy("read", index),))
    monkeypatch.setattr(stream, "_writes", lambda index: (copy("write", index),))
    monkeypatch.setattr(stream, "_post_write", lambda index: copy("post", index))
    stream.prime(buffers if early_prime else None)
    for shard in range(2):
        if shard:
            stream.start_deferred_writes(shard * period)
        for local in range(period):
            index = shard * period + local
            stream.acquire_rolled(index)
            assert ("read wait", index) in events
            if index >= posts:
                assert ("post wait", index - posts) in events
            events.append(("recur", index))
            stream.release_rolled(index)
        if shard == 0:
            first_shard_done = len(events)
    stream.finish_rolled()

    for kind in ("write", "post"):
        assert sorted(i for e, i in events if e == f"{kind} wait") == list(
            range(chunks)
        )
    for index in range(chunks):
        assert events.index(("recur", index)) < events.index(("post start", index))
    deferred = [
        i for e, i in events[first_shard_done:] if e == "post start" and i < period
    ]
    assert deferred == list(range(period - count, period))


def test_read_ahead_refuses_deferred_writes_past_its_buffers():
    """Three ahead in four buffers reads into a deferred chunk's buffer before the next
    shard starts its write unless at most one chunk a period is deferred."""
    buffer = SimpleNamespace(shape=(4,), at=collections.defaultdict(int))
    with pytest.raises(ValueError, match="before their buffers drain"):
        kernel.KdaStateStream(
            None,
            None,
            None,
            None,
            buffer,
            buffer,
            None,
            None,
            chunk=4,
            chunks=6,
            read_ahead=3,
            deferred_writes=(3, 2),
        )
