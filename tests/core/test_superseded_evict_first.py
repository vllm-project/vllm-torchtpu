# SPDX-License-Identifier: Apache-2.0
"""Superseded checkpoints evicted first (b1 form, VLLM_TPU_MAMBA_SUPERSEDED_EVICT_FIRST).

On a real vLLM BlockPool: a freed superseded checkpoint goes to the evict-first end and the next allocation takes
it (the control, without the patch, takes the oldest freed block); its hash leaves the prefix cache when it is
taken, so no later lookup reads it; an unmarked checkpoint and a block another holder still references stay
where the free put them; random alloc / free / mark cycles leak no ID and leave no referenced block in the
queue; the victim store still skips the superseded block (counted, not stored); the knob is refused without the
marks.
"""

from __future__ import annotations

import os
import random

import pytest

if os.environ.get("Q38_FORM", "") != "b1":
    pytest.skip("b1 form test: run with Q38_FORM=b1", allow_module_level=True)

from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_utils import FreeKVCacheBlockQueue, make_block_hash_with_group_id  # noqa: E402

from vllm_torchtpu.core import mamba_checkpoint_retention as mcr  # noqa: E402
from vllm_torchtpu.offload import victim  # noqa: E402

STATE = 1


def _hash(tag: str, group: int = STATE):
    return make_block_hash_with_group_id(tag.encode().ljust(32, b"\0"), group)


def _cache(pool, block, tag, group=STATE):
    h = _hash(tag, group)
    block._block_hash = h
    pool.cached_block_hash_to_block.insert(h, block)
    return h


def _queue_ids(pool):
    q = pool.free_block_queue
    out, b = [], q.fake_free_list_head.next_free_block
    while b is not None and b is not q.fake_free_list_tail:
        out.append(b.block_id)
        b = b.next_free_block
    return out


@pytest.fixture
def patched():
    saved = {n: FreeKVCacheBlockQueue.__dict__[n] for n in ("append", "append_n")}
    mcr._superseded.clear()
    mcr._patch_superseded_evict_first()
    yield
    for n, fn in saved.items():
        setattr(FreeKVCacheBlockQueue, n, fn)
    if "_q38_superseded_front" in FreeKVCacheBlockQueue.__dict__:
        delattr(FreeKVCacheBlockQueue, "_q38_superseded_front")
    mcr._superseded.clear()


def _scenario(pool):
    """Six cached blocks freed in order (the 4th superseded), then one allocation; returns the ID it takes."""
    got = pool.get_new_blocks(6)
    hashes = [_cache(pool, b, f"c{i}") for i, b in enumerate(got)]
    mcr._superseded[hashes[3]] = None
    pool.free_blocks(got)
    return got, hashes, pool.get_new_blocks(1)[0].block_id


def test_control_takes_the_oldest_freed_block():
    mcr._superseded.clear()
    pool = BlockPool(7, enable_caching=True, hash_block_size=3200)
    got, _, taken = _scenario(pool)
    assert taken == got[0].block_id
    mcr._superseded.clear()


def test_superseded_goes_first_and_leaves_the_cache(patched):
    pool = BlockPool(7, enable_caching=True, hash_block_size=3200)
    got, hashes, taken = _scenario(pool)
    assert taken == got[3].block_id
    assert pool.cached_block_hash_to_block.get_one_block(hashes[3]) is None
    # The other five keep their order and their hashes.
    assert _queue_ids(pool) == [b.block_id for i, b in enumerate(got) if i != 3]
    assert all(pool.cached_block_hash_to_block.get_one_block(h) is not None for i, h in enumerate(hashes) if i != 3)
    assert mcr.superseded_fronted >= 1


def test_shared_superseded_block_moves_only_at_its_last_free(patched):
    pool = BlockPool(5, enable_caching=True, hash_block_size=3200)
    got = pool.get_new_blocks(4)
    h = _cache(pool, got[1], "shared")
    for i in (0, 2, 3):
        _cache(pool, got[i], f"o{i}")
    mcr._superseded[h] = None
    pool.touch([got[1]])  # a second holder
    pool.free_blocks(got)
    assert got[1].ref_cnt == 1 and got[1].block_id not in _queue_ids(pool)
    pool.free_blocks([got[1]])
    assert _queue_ids(pool)[0] == got[1].block_id


def test_unmarked_checkpoint_stays_at_the_recent_end(patched):
    pool = BlockPool(4, enable_caching=True, hash_block_size=3200)
    got = pool.get_new_blocks(3)
    for i, b in enumerate(got):
        _cache(pool, b, f"j{i}")
    pool.free_blocks(got)
    assert _queue_ids(pool) == [b.block_id for b in got]


def test_planted_pinned_or_active_checkpoint_never_reaches_the_head(patched):
    pool = BlockPool(6, enable_caching=True, hash_block_size=3200)
    got = pool.get_new_blocks(5)
    hashes = [_cache(pool, b, f"p{i}") for i, b in enumerate(got)]
    # got[0]: superseded but still referenced (a pinned checkpoint's hold); got[1]: an active (unmarked)
    # checkpoint; got[2]: superseded and freed.
    mcr._superseded[hashes[0]] = None
    mcr._superseded[hashes[2]] = None
    pool.touch([got[0]])
    pool.free_blocks(got)
    assert _queue_ids(pool) == [got[i].block_id for i in (2, 1, 3, 4)]
    assert got[0].ref_cnt == 1
    # A direct call with the referenced block and the active checkpoint moves neither.
    before = _queue_ids(pool)
    assert mcr.front_superseded(pool.free_block_queue, [got[0], got[1]]) == 0
    assert _queue_ids(pool) == before
    # Allocation takes the freed superseded block first and never the referenced one.
    taken = [b.block_id for b in pool.get_new_blocks(4)]
    assert taken[0] == got[2].block_id and got[0].block_id not in taken
    assert pool.cached_block_hash_to_block.get_one_block(hashes[0]) is got[0]


def test_random_cycles_leak_no_id(patched):
    rng = random.Random(7)
    n = 64
    pool = BlockPool(n + 1, enable_caching=True, hash_block_size=3200)
    held: list = []
    tag = 0
    for _ in range(3000):
        if held and (rng.random() < 0.5 or pool.get_num_free_blocks() < 4):
            k = rng.randrange(len(held))
            blocks = held.pop(k)
            for b in blocks:
                if b.block_hash is None and rng.random() < 0.8:
                    tag += 1
                    h = _cache(pool, b, f"r{tag}", rng.choice((0, STATE)))
                    if rng.random() < 0.3:
                        mcr._superseded[h] = None
            pool.free_blocks(blocks)
        else:
            want = rng.randint(1, 4)
            if pool.get_num_free_blocks() >= want:
                held.append(pool.get_new_blocks(want))
        in_queue = _queue_ids(pool)
        assert len(in_queue) == len(set(in_queue)) == pool.free_block_queue.num_free_blocks
        assert len(in_queue) + sum(len(h) for h in held) == n
        assert all(pool.blocks[i].ref_cnt == 0 for i in in_queue)


def test_victim_store_still_skips_a_fronted_superseded_block(patched):
    pool = BlockPool(4, enable_caching=True, hash_block_size=3200)
    got = pool.get_new_blocks(3)
    hs = [_cache(pool, b, f"v{i}") for i, b in enumerate(got)]
    mcr._superseded[hs[2]] = None
    victims = [victim.Victim(b.block_id, h, 0) for b, h in zip(got, hs)]
    keep, counts = victim.select_victims(victims, step=10, min_age=1, offload_groups={STATE}, skip=mcr.take_superseded)
    assert counts["victim_superseded"] == 1 and len(keep) == 2


def test_knob_refused_without_marks(monkeypatch):
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    if getattr(MambaManager.cache_blocks, mcr._PATCH_FLAG, False):
        pytest.skip("retention patch already installed in this process")
    monkeypatch.setenv("VLLM_TPU_MAMBA_SUPERSEDED_EVICT_FIRST", "1")
    monkeypatch.setenv("VLLM_TPU_MAMBA_PIN_HIT_CHECKPOINT", "1")
    monkeypatch.delenv("VLLM_TPU_OFFLOAD_SKIP_SUPERSEDED_CHECKPOINTS", raising=False)
    with pytest.raises(ValueError, match="SKIP_SUPERSEDED"):
        mcr.patch_mamba_checkpoint_retention()
    assert not getattr(MambaManager.cache_blocks, mcr._PATCH_FLAG, False)
