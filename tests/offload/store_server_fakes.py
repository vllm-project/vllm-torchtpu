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
"""Store-server factories for CPU tests: a `RaidenOffloadingManager` on the
fake Raiden store, built inside a store-server process (or in-process for the
reference run)."""

FACTORY = "tests.offload.store_server_fakes:fake_manager"


def fake_manager(
    *, name: str = "store", registry: bool = False, fail: bool = False, **kwargs
):
    from tests.offload.test_raiden_store_offload import (
        FakeKVCacheStore,
        make_global_manager,
        make_manager,
    )

    if fail:
        raise RuntimeError("fake store refused to start")
    store = FakeKVCacheStore()
    store.raiden_id = f"fake-{name}"
    make = make_global_manager if registry else make_manager
    return make(store, **kwargs)


def calls(manager):
    """The fake store's call log as plain data (picklable, comparable)."""
    out = []
    for c in manager._store.calls:
        args = []
        for a in c.args:
            if isinstance(a, list):
                args.append(
                    [
                        (v.status.name, getattr(v, "device_block_id", None))
                        if hasattr(v, "status")
                        else v
                        for v in a
                    ]
                )
            elif callable(a):
                args.append("<callback>")
            elif isinstance(a, (bytes, str, int, bool, type(None))):
                args.append(a)
            else:
                args.append(type(a).__name__)
        out.append((c.name, args))
    return out


def publish_remote(manager, hashes, peer, host_base=100):
    """``peer`` holds ``hashes``: the registry view of ``manager``'s store
    answers them REMOTE (one peer id object, as the fake read_remote checks
    peers by identity)."""
    from tests.offload.test_raiden_store_offload import (
        FakeBlockStatus,
        FakeRaidenBlockId,
    )

    for i, h in enumerate(hashes):
        manager._store.global_entries[h] = FakeRaidenBlockId(
            raiden_id=peer, host_block_id=host_base + i, status=FakeBlockStatus.REMOTE
        )


def seed_host(manager, hashes):
    """``hashes`` are resident on ``manager``'s host pool."""
    from tests.offload.test_raiden_store_offload import FakeBlockStatus, _Entry

    for h in hashes:
        manager._store.entries[h] = _Entry(status=FakeBlockStatus.HOST)
