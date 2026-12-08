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
"""`count_resident_prefix` probes in doubling batches up to the first miss and
answers as one probe over every key would."""

import random

from tests.offload.test_raiden_store_offload import (
    FakeBlockStatus,
    FakeKVCacheStore,
    _Entry,
    _group_key,
    make_manager,
    sub_hashes,
)

F = 2  # device_block_size_factor
_RESIDENT = (FakeBlockStatus.HOST, FakeBlockStatus.HOST_AND_HBM)


def _expected(store, keys) -> int:
    """One-probe reference: leading resident sub-hashes // F."""
    n = 0
    for h in (h for k in keys for h in sub_hashes(k, F)):
        e = store.entries.get(h)
        if e is None or e.status not in _RESIDENT:
            break
        n += 1
    return n // F


def _lookups(store):
    return [c.args[0] for c in store.calls if c.name == "lookup"]


def test_matches_single_probe_on_random_residency():
    rng = random.Random(0)
    statuses = list(FakeBlockStatus) + [None, None]
    for _ in range(300):
        store = FakeKVCacheStore()
        m = make_manager(store, device_block_size_factor=F)
        keys = [_group_key(i, 0) for i in range(rng.randrange(0, 70))]
        run = rng.randrange(0, len(keys) + 1)
        for i, k in enumerate(keys):
            for h in sub_hashes(k, F):
                status = (
                    rng.choice(_RESIDENT) if i < run else rng.choice(statuses)
                )
                if status is not None:
                    store.entries[h] = _Entry(status=status)
        want = _expected(store, keys)
        assert m.count_resident_prefix(keys) == want
        assert m.count_resident_prefix(iter(keys)) == want
        assert all(e.pin_count == 0 for e in store.entries.values())


def test_stops_probing_at_the_first_miss():
    store = FakeKVCacheStore()
    m = make_manager(store, device_block_size_factor=F)
    keys = [_group_key(i, 0) for i in range(100)]
    for k in keys[:5]:
        for h in sub_hashes(k, F):
            store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
    store.calls.clear()
    assert m.count_resident_prefix(iter(keys)) == 5
    # Batches of 4 then 8 keys: the miss at key 5 ends it.
    assert [len(b) for b in _lookups(store)] == [4 * F, 8 * F]


def test_empty_keys_probe_nothing():
    store = FakeKVCacheStore()
    m = make_manager(store, device_block_size_factor=F)
    assert m.count_resident_prefix([]) == 0
    assert m.count_resident_prefix(iter(())) == 0
    assert _lookups(store) == []
