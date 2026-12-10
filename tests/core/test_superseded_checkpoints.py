# SPDX-License-Identifier: Apache-2.0
"""Superseded checkpoints kept out of the victim host tier (b1 form).

VLLM_TPU_OFFLOAD_SKIP_SUPERSEDED_CHECKPOINTS: a checkpoint a request resumed from
and passed with a newer one of its own is marked at the request's free, the victim
store skips it, and junctions and unpassed resumes stay storable. The control runs
the same victims with no skip predicate and stores every one.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

if os.environ.get("Q38_FORM", "") != "b1":
    pytest.skip("b1 form test: run with Q38_FORM=b1", allow_module_level=True)

from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id  # noqa: E402

from vllm_torchtpu.core import mamba_checkpoint_retention as mcr  # noqa: E402
from vllm_torchtpu.offload import victim  # noqa: E402

BLOCK = 3200


def _hash(tag: str, group: int = 0):
    return make_block_hash_with_group_id(tag.encode().ljust(32, b"\0"), group)


def _block(block_id: int, tag: str, boundary_blocks: int, group: int = 0):
    return SimpleNamespace(
        block_id=block_id,
        block_hash=_hash(tag, group),
        block_hash_num_tokens=boundary_blocks * BLOCK,
    )


@pytest.fixture(autouse=True)
def _clean():
    mcr._superseded.clear()
    mcr._junctions.clear()
    yield
    mcr._superseded.clear()
    mcr._junctions.clear()


def test_resumed_checkpoint_passed_by_own_newer_one_is_superseded():
    resumed = _block(1, "turn1", 5)
    own = _block(2, "turn2", 8)
    mcr._mark_superseded([resumed, own], {own.block_id: (own, False)})
    assert mcr.is_superseded(resumed.block_hash)
    assert not mcr.is_superseded(own.block_hash)


def test_junction_is_never_marked_and_unpassed_resume_is_unmarked():
    # A sibling published a junction at 3 below its own newest at 6.
    junction = _block(3, "head", 3)
    sib = _block(4, "sib", 6)
    mcr._mark_superseded([junction, sib], {3: (junction, False), 4: (sib, False)})
    assert not mcr.is_superseded(junction.block_hash)
    # A later sibling resumes from the junction and passes it: still not marked.
    other = _block(5, "other", 7)
    mcr._mark_superseded([junction, other], {5: (other, False)})
    assert not mcr.is_superseded(junction.block_hash)
    # A checkpoint marked earlier and resumed by a request that publishes
    # nothing newer is the newest of that branch again.
    old = _block(6, "old", 4)
    newer = _block(7, "newer", 9)
    mcr._mark_superseded([old, newer], {7: (newer, False)})
    assert mcr.is_superseded(old.block_hash)
    mcr._mark_superseded([old], {})
    assert not mcr.is_superseded(old.block_hash)


def _victims(blocks):
    return [victim.Victim(b.block_id, b.block_hash, 0) for b in blocks]


@pytest.mark.parametrize("skip_on", [True, False])
def test_victim_store_skips_superseded_state_blocks(skip_on):
    resumed = [_block(10 + g, "t1", 5, g) for g in range(4)]
    own = [_block(20 + g, "t2", 8, g) for g in range(4)]
    for g in range(4):
        mcr._mark_superseded([resumed[g], own[g]], {own[g].block_id: (own[g], False)})
    attention = [_block(30, "kv", 5, 4)]
    keep, counts = victim.select_victims(
        _victims(resumed + own + attention),
        step=10,
        min_age=1,
        offload_groups={0, 1, 2, 3, 4},
        skip=mcr.take_superseded if skip_on else None,
    )
    stored = {b for _, b in keep}
    if skip_on:
        assert stored == {20, 21, 22, 23, 30}
        assert counts["victim_superseded"] == 4
        # the mark goes with the evicted block
        assert not any(mcr.is_superseded(b.block_hash) for b in resumed)
    else:
        assert stored == {10, 11, 12, 13, 20, 21, 22, 23, 30}
        assert counts["victim_superseded"] == 0


def test_marks_are_capped(monkeypatch):
    monkeypatch.setattr(mcr, "_MARK_CAP", 3)
    for i in range(5):
        mcr._remember(mcr._superseded, _hash(f"h{i}"))
    assert list(mcr._superseded) == [_hash("h2"), _hash("h3"), _hash("h4")]
