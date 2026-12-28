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
"""The prefix-cache epoch and change log are registry patches.

Importing the scheduler must leave vLLM's block pool, KV cache manager and
scheduler exactly as main's same-step patch left them. The patch registry
installs the epoch counters and then the change log, both after the same-step
patch, and each entry is idempotent. Neither installs before the same-step
patch.
"""

import dataclasses
import functools
import inspect
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_block_hash,
    make_block_hash_with_group_id,
)

from vllm_torchtpu.core import prefix_change_log

_SCRIPT = textwrap.dedent(
    """
    import vllm_torchtpu
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm_torchtpu import patch_registry

    def methods():
        return (
            BlockPool._insert_block_hash,
            BlockPool._remove_cached_block_hashes,
            BlockPool.reset_prefix_cache,
            BlockPool.get_cached_block,
            KVCacheManager.new_step_starts,
            Scheduler.schedule,
        )

    upstream = methods()
    import vllm_torchtpu.core.prefix_aware_scheduler  # noqa: F401
    from vllm_torchtpu.core import prefix_change_log

    assert methods() == upstream, "importing the scheduler patched vLLM"
    # Both layers wait for the same-step patch, which must sit inside them.
    assert prefix_change_log.install_epoch() is False, "epoch before same-step"
    assert prefix_change_log.install() is False, "change log before same-step"
    assert not prefix_change_log.epoch_installed()
    assert methods() == upstream

    vllm_torchtpu._patch_vllm_same_step_prefix_hits()
    before = methods()
    assert not prefix_change_log.epoch_installed()
    assert prefix_change_log.install() is False, "change log without epoch counters"
    assert methods() == before

    targets = [
        p.target
        for p in patch_registry.PATCHES
        if p.target.startswith("vllm_torchtpu.core.prefix_change_log:")
    ]
    assert targets == [
        "vllm_torchtpu.core.prefix_change_log:install_epoch",
        "vllm_torchtpu.core.prefix_change_log:install",
    ], targets
    for target in targets:
        assert patch_registry._invoke(target) is None, target
    after = methods()
    assert prefix_change_log.epoch_installed() and prefix_change_log.installed()
    assert after[3] is before[3] and after[5] is before[5]
    assert all(a is not b for a, b in zip(after[:3], before[:3]))
    assert after[4] is not before[4]
    for target in targets:
        patch_registry._invoke(target)
    assert methods() == after, "the registry entries are not idempotent"
    print("REGISTRY-INSTALL-OK")
    """
)


def test_import_leaves_vllm_unpatched_and_the_registry_installs():
    result = subprocess.run(
        [sys.executable, "-c", _SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert "REGISTRY-INSTALL-OK" in result.stdout


def _put_back_upstream(monkeypatch):
    """Puts back upstream's methods; `monkeypatch` restores the process's own
    after the test."""
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    methods = (
        (BlockPool, "_insert_block_hash"),
        (BlockPool, "_remove_cached_block_hashes"),
        (BlockPool, "reset_prefix_cache"),
        (BlockPool, "get_cached_block"),
        (KVCacheManager, "new_step_starts"),
    )
    for owner, name in methods:
        monkeypatch.setattr(owner, name, inspect.unwrap(getattr(owner, name)))
    return lambda: [getattr(owner, name) for owner, name in methods]


def test_the_epoch_counters_wait_for_the_same_step_patch(monkeypatch):
    methods = _put_back_upstream(monkeypatch)
    upstream = methods()
    assert prefix_change_log.install_epoch() is False
    assert not prefix_change_log.epoch_installed()
    assert methods() == upstream


def test_the_change_log_waits_for_the_same_step_patch(monkeypatch):
    """Even over epoch counters, the change log does not install while the
    same-step patch is missing."""
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    methods = _put_back_upstream(monkeypatch)
    for owner, name in (
        (BlockPool, "_insert_block_hash"),
        (BlockPool, "_remove_cached_block_hashes"),
        (BlockPool, "reset_prefix_cache"),
        (KVCacheManager, "new_step_starts"),
    ):
        counted = functools.wraps(getattr(owner, name))(lambda *a, **k: None)
        setattr(counted, prefix_change_log._EPOCH_MARK, True)
        monkeypatch.setattr(owner, name, counted)
    marked = methods()
    assert prefix_change_log.install() is False
    assert not prefix_change_log.installed()
    assert methods() == marked


def test_the_unwritten_clear_logs_vllms_block_hash():
    """Clearing the unwritten set logs each unwritten block's key, read from
    vLLM's ``KVCacheBlock.block_hash`` directly: a block without that field
    raises instead of leaving its key out of the log, which would keep a memo
    taken while the block was unwritten valid."""
    assert "block_hash" in {f.name for f in dataclasses.fields(KVCacheBlock)}
    key = make_block_hash_with_group_id(BlockHash(b"k" * 32), 0)
    cached, uncached = KVCacheBlock(0), KVCacheBlock(1)
    cached.block_hash = key
    pool = SimpleNamespace(blocks=[cached, uncached], cached_block_hashes_by_block={})
    d = pool.__dict__
    d[prefix_change_log.LOG] = []
    d[prefix_change_log.UNWRITTEN] = {0, 1}
    d[prefix_change_log.EPOCH] = 4
    prefix_change_log.log_unwritten_clear(pool)
    assert d[prefix_change_log.LOG] == [(5, key[:-4])]

    pool.blocks = [SimpleNamespace(block_id=0), uncached]
    with pytest.raises(AttributeError, match="block_hash"):
        prefix_change_log.log_unwritten_clear(pool)


def test_the_log_reads_vllms_keys_and_block_index_directly():
    """A logged key is vLLM's ``get_block_hash`` of the cached key, for the
    block's own key and every key ``cached_block_hashes_by_block`` holds for
    it. That index is read directly: a pool without it raises instead of
    leaving those keys out of the log."""
    key = make_block_hash_with_group_id(BlockHash(b"k" * 32), 0)
    other = make_block_hash_with_group_id(BlockHash(b"o" * 32), 1)
    block = KVCacheBlock(0)
    block.block_hash = key
    pool = SimpleNamespace(blocks=[block], cached_block_hashes_by_block={0: {other}})
    d = pool.__dict__
    d[prefix_change_log.LOG] = []
    d[prefix_change_log.UNWRITTEN] = {0}
    d[prefix_change_log.EPOCH] = 1
    prefix_change_log.log_unwritten_clear(pool)
    assert d[prefix_change_log.LOG] == [
        (2, get_block_hash(key)),
        (2, get_block_hash(other)),
    ]

    del pool.cached_block_hashes_by_block
    with pytest.raises(AttributeError, match="cached_block_hashes_by_block"):
        prefix_change_log.log_unwritten_clear(pool)
