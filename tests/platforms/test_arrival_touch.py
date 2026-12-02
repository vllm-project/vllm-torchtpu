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
"""Unit tests for VLLM_TPU_ARRIVAL_TOUCH (core/arrival_touch.py)."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_offload.base import make_offload_key

from vllm_torchtpu.core import arrival_touch


class _FakeFreeBlock:
    def __init__(
        self,
        block_id: int,
        block_hash: bytes = b"h",
        ref_cnt: int = 0,
        is_null: bool = False,
        linked: bool = True,
    ) -> None:
        self.block_id = block_id
        self.block_hash = block_hash
        self.ref_cnt = ref_cnt
        self.is_null = is_null
        self.prev_free_block = object() if linked else None
        self.next_free_block = object() if linked else None


class _FakeFreeQueue:
    def __init__(
        self,
        blocks: list[_FakeFreeBlock],
        tap: SimpleNamespace | None = None,
        fail_on_id: int | None = None,
    ) -> None:
        self.items: list[_FakeFreeBlock] = list(blocks)
        self.tap = tap
        self.fail_on_id = fail_on_id

    def remove(self, block: _FakeFreeBlock) -> None:
        if self.fail_on_id is not None and block.block_id == self.fail_on_id:
            raise RuntimeError("injected queue error")
        self.items.remove(block)

    def append_n(self, blocks: list[_FakeFreeBlock]) -> None:
        for b in blocks:
            self.items.append(b)
            if self.tap is not None and not b.is_null:
                self.tap.freed_at[b.block_id] = self.tap.step


def test_hbm_touch_order_refcnt_without_offload_victim():
    a0 = _FakeFreeBlock(10)
    a1 = _FakeFreeBlock(11)
    a2 = _FakeFreeBlock(12)
    pinned_a = _FakeFreeBlock(13, ref_cnt=1)
    unlinked = _FakeFreeBlock(14, linked=False)
    old_ckpt = _FakeFreeBlock(20)
    new_ckpt = _FakeFreeBlock(22)
    other = _FakeFreeBlock(99)

    fq = _FakeFreeQueue([a0, a1, a2, old_ckpt, new_ckpt, other])
    cached = {
        (b"h0", (1,)): [a0],
        (b"h1", (1,)): [a1],
        (b"h2", (1,)): [a2],
        (b"h0", (2,)): [pinned_a],
        (b"h1", (2,)): [unlinked],
        (b"h0", (0,)): [old_ckpt],
        (b"h2", (0,)): [new_ckpt],
    }
    pool = SimpleNamespace(
        hash_block_size=16,
        free_block_queue=fq,
        get_cached_block=lambda h, gids: cached.get((h, tuple(gids))),
    )
    moved, conv_tok, attn_tok = arrival_touch._touch_hbm_blocks(
        pool,
        [b"h0", b"h1", b"h2"],
        num_tokens=3 * 16 + 1,
        attn_gids=[1, 2],
        state_gids=[0],
    )
    # min_attn_hit is 2 (group 2 stopped at index 2); rightmost ckpt in [0, 2) is h0.
    assert attn_tok == 2 * 16
    assert conv_tok == 1 * 16
    # Moved blocks: a2, a1, a0 (tail-first), old_ckpt (last -> MRU).
    assert moved == 4
    assert [b.block_id for b in fq.items] == [22, 99, 12, 11, 10, 20]
    for b in (a0, a1, a2, old_ckpt, new_ckpt, other):
        assert b.ref_cnt == 0
    assert pinned_a.ref_cnt == 1


def test_hbm_touch_preserves_optional_victim_stamps(monkeypatch):
    tap = SimpleNamespace(step=50, freed_at={10: 3, 11: 4, 22: 5})
    fake_victim = types.ModuleType("vllm_torchtpu.offload.victim")
    fake_victim.active_tap = lambda: tap  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm_torchtpu.offload.victim", fake_victim)

    a0, a1, a2 = _FakeFreeBlock(10), _FakeFreeBlock(11), _FakeFreeBlock(12)
    other = _FakeFreeBlock(22)
    fq = _FakeFreeQueue([a0, a1, a2, other], tap=tap)
    moved = arrival_touch._requeue_tail_preserving_stamps(fq, [a2, a1, a0])
    assert moved == 3
    assert [b.block_id for b in fq.items] == [22, 12, 11, 10]
    assert tap.freed_at[10] == 3
    assert tap.freed_at[11] == 4
    assert tap.freed_at[22] == 5
    assert 12 not in tap.freed_at


def test_rollback_restores_removed_blocks_on_exception():
    b0, b1, b2 = _FakeFreeBlock(1), _FakeFreeBlock(2), _FakeFreeBlock(3)
    fq = _FakeFreeQueue([b0, b1, b2], fail_on_id=2)
    with pytest.raises(RuntimeError, match="injected queue error"):
        arrival_touch._requeue_tail_preserving_stamps(fq, [b0, b1])
    assert sorted(b.block_id for b in fq.items) == [1, 2, 3]


def test_host_tier_touch_calls_manager_touch():
    touched: list[bytes] = []
    manager = SimpleNamespace(touch=lambda keys, ctx: touched.extend(keys))
    attn_cfg = SimpleNamespace(
        group_idx=4,
        tokens_per_chunk=16,
        hashes_per_chunk=1,
        sliding_window_size_in_chunks=None,
        is_eagle_group=False,
    )
    state_cfg = SimpleNamespace(
        group_idx=0,
        tokens_per_chunk=16,
        hashes_per_chunk=1,
        sliding_window_size_in_chunks=1,
        is_eagle_group=False,
    )
    offload_sched = SimpleNamespace(
        _raiden_manager=manager,
        config=SimpleNamespace(kv_group_configs=(attn_cfg, state_cfg)),
        host_resident_tokens=lambda req, local: 32 if local == 16 else 0,
    )
    child = SimpleNamespace(
        host_tier_hit_tokens=lambda r, local: 32,
        connector_scheduler=offload_sched,
    )
    multi = SimpleNamespace(sub_connectors=[SimpleNamespace(), child])
    req = SimpleNamespace(
        request_id="r1",
        num_tokens=50,
        block_hashes=[b"b0", b"b1", b"b2"],
    )
    n = arrival_touch.touch_host_tier_prefix(multi, req, convergent_tokens=16)
    assert n == 3
    assert touched == [
        make_offload_key(b"b1", 4),
        make_offload_key(b"b2", 4),
        make_offload_key(b"b2", 0),
    ]


def test_patch_inert_when_default_off(monkeypatch):
    monkeypatch.setattr(Scheduler, "add_request", Scheduler.add_request)
    orig = Scheduler.add_request
    monkeypatch.delenv("VLLM_TPU_ARRIVAL_TOUCH", raising=False)
    arrival_touch.patch_arrival_touch()
    assert Scheduler.add_request is orig


def test_patch_add_request_skips_duplicate(monkeypatch):
    calls: list[str] = []

    def _stub_add(self, r):
        self.requests[r.request_id] = r
        self.waiting.append(r)

    monkeypatch.setattr(Scheduler, "add_request", _stub_add)
    monkeypatch.setattr(
        arrival_touch,
        "touch_on_arrival",
        lambda s, r: (calls.append(r.request_id) or (2, 1)),
    )
    monkeypatch.setenv("VLLM_TPU_ARRIVAL_TOUCH", "1")
    arrival_touch.patch_arrival_touch()

    sched = Scheduler.__new__(Scheduler)
    sched.requests = {}
    sched.waiting = []
    r1 = SimpleNamespace(request_id="r1")
    sched.add_request(r1)
    sched.add_request(r1)  # duplicate -> must NOT re-touch
    assert calls == ["r1"]
    stats = sched.__dict__[arrival_touch._STATE_ATTR]
    assert stats["reqs"] == 1
    assert stats["hbm_blocks"] == 2
    assert stats["tier_keys"] == 1
