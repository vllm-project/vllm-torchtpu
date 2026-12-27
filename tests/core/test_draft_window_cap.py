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
"""pp_draft_kv_window: prefix-hit caps (local and host), window admission,
the KVCacheManager hooks, the per-step slot-map channel, and the packed rows
a request ships end to end (CPU)."""

import types

import jax.numpy as jnp
import numpy as np
import pytest

from vllm_torchtpu.core import draft_window as dw


def _geom(**kw):
    args = dict(
        window_tokens=4096, block_tokens=128, align_tokens=1024, max_live=4, finished=4
    )
    args.update(kw)
    return dw.DraftWindowGeometry(**args)


# -- caps ---------------------------------------------------------------------


def test_extension_of_a_finished_window_is_not_capped():
    pool = dw.DraftWindowPool(_geom())
    a = list(range(1000, 1080))  # n_a = 80 blocks = 10240 tokens
    pool.note_allocation("a", 10240, a, 0)
    pool.release("a")
    # B extends A by 300 tokens: its hit ends at A's end.
    assert pool.cap_local(10540, 10240, a) == 10240
    assert pool.capped_local == 0


def test_branch_off_is_capped_at_the_first_missing_block():
    pool = dw.DraftWindowPool(_geom())
    a = list(range(1000, 1080))
    pool.note_allocation("a", 10240, a, 0)  # window: blocks 48..79
    pool.release("a")
    # B shares A's first 50 blocks then branches, n_b = 60 blocks: its
    # window starts at block align_down(7680 - 4096, 1024) / 128 = 24.
    assert pool.cap_local(60 * 128, 50 * 128, a[:50]) == 24 * 128
    assert pool.capped_local == 1
    # A hit ending before B's window needs no draft at all.
    assert pool.cap_local(100 * 128, 20 * 128, a[:20]) == 20 * 128
    # A copy-on-write tail inside the window is cut to the block.
    assert pool.cap_local(10400, 10240 - 40, a) == 79 * 128
    assert pool.cap_local(10400, 0, a) == 0


def test_host_cap_stops_at_the_first_invalid_hash():
    pool = dw.DraftWindowPool(_geom())
    hashes = [f"h{i}" for i in range(60)]
    n = 60 * 128  # window from block 24
    assert pool.cap_host(n, 10 * 128, hashes) == 14 * 128
    for i in range(24, 40):
        pool._set_host_valid(f"h{i}", True)
    assert pool.cap_host(n, 10 * 128, hashes) == 30 * 128
    assert pool.cap_host(n, 30 * 128, hashes) == 10 * 128
    for i in range(40, 60):
        pool._set_host_valid(f"h{i}", True)
    assert pool.cap_host(n, 10 * 128, hashes) is None


def test_admission_promises_whole_windows():
    g = _geom(max_live=1, finished=1)  # 80 slots
    pool = dw.DraftWindowPool(g)
    assert pool.window_need(5120, 0) == 32
    assert pool.window_need(5120, 4096) == 8
    assert pool.reserve("a", 40) and pool.reserve("b", 40)
    assert not pool.reserve("c", 1)
    # a's chunks consume its promise; c is admitted once a is gone.
    pool.note_allocation("a", 40 * 128 + 1023, list(range(41)), 0)
    assert pool._reserved["a"] == 40 - 33
    pool.release("a")
    pool.unreserve("b")
    assert pool.reserve("c", 80)


# -- KVCacheManager hooks -----------------------------------------------------


class _Blocks:
    def __init__(self, ids):
        self.blocks = (list(ids),)

    def get_block_ids(self):
        return (list(self.blocks[0]),)


def test_kv_cache_manager_hooks(monkeypatch):
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    state = {"blocks": {}}

    def get_computed_blocks(self, request):
        ids = request.cached
        return _Blocks(ids), len(ids) * 128, 0

    def allocate_slots(
        self,
        request,
        num_new_tokens,
        num_new_computed_tokens=0,
        new_computed_blocks=None,
        num_lookahead_tokens=0,
        num_external_computed_tokens=0,
        **kw,
    ):
        have = state["blocks"].setdefault(request.request_id, [])
        if new_computed_blocks is not None and not have:
            have.extend(new_computed_blocks.blocks[0])
        end = request.num_computed_tokens + num_new_computed_tokens + num_new_tokens
        while len(have) * 128 < end:
            have.append(500 + len(have) + 100 * len(state["blocks"]))
        return object()

    def free(self, request):
        state["blocks"].pop(request.request_id, None)

    def get_block_ids(self, req_id):
        return (list(state["blocks"][req_id]),)

    def create_kv_cache_blocks(self, blocks):
        return _Blocks(blocks[0])

    for name, fn in (
        ("get_computed_blocks", get_computed_blocks),
        ("allocate_slots", allocate_slots),
        ("free", free),
        ("get_block_ids", get_block_ids),
        ("create_kv_cache_blocks", create_kv_cache_blocks),
    ):
        monkeypatch.setattr(KVCacheManager, name, fn)
    monkeypatch.setattr(KVCacheManager, "_tpu_draft_window_patch", False, raising=False)
    dw.install_scheduler_hooks()
    kvm = object.__new__(KVCacheManager)
    req = types.SimpleNamespace(
        request_id="r", num_prompt_tokens=6000, num_computed_tokens=0, cached=[]
    )
    # Knob off (no pool): pass-through.
    assert kvm.get_computed_blocks(req)[1] == 0
    pool = dw.DraftWindowPool(_geom(max_live=1, finished=0))  # 40 slots
    dw.set_pool(pool)
    try:
        assert kvm.allocate_slots(req, 2048) is not None
        req.num_computed_tokens = 2048
        assert kvm.allocate_slots(req, 6000 - 2048) is not None
        assert pool.num_mapped == 39  # window blocks 8..46
        assert all(s >= 0 for _, s in pool.drain_updates())
        # A second request cannot be admitted until r frees.
        other = types.SimpleNamespace(
            request_id="o", num_prompt_tokens=6000, num_computed_tokens=0, cached=[]
        )
        assert kvm.allocate_slots(other, 2048) is None
        kvm.free(req)
        assert pool.knows("r") is False
        r_blocks = [600 + i for i in range(47)]  # the fake pool's ids for r
        # A hit on r's blocks whose window r drafted: not capped.
        other.cached = r_blocks[:30]
        blocks, hit, _ = kvm.get_computed_blocks(other)
        assert hit == 30 * 128 and len(blocks.blocks[0]) == 30
        # A shorter branch whose window starts at block 0 (r never drafted
        # blocks 0..7): capped to nothing.
        other.num_prompt_tokens = 5000
        blocks, hit, _ = kvm.get_computed_blocks(other)
        assert hit == 0 and blocks.blocks[0] == []
    finally:
        dw.set_pool(None)


def test_setup_scheduler_rejects_fine_hash_units(monkeypatch):
    g = _geom()
    monkeypatch.setattr(dw, "geometry", lambda cfg: g)
    monkeypatch.setattr(dw, "install_scheduler_hooks", lambda: None)
    cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(prefix_match_unit=16)
    )
    with pytest.raises(ValueError, match="prefix_match_unit"):
        dw.setup_scheduler(cfg)
    cfg.cache_config.prefix_match_unit = None
    try:
        assert dw.setup_scheduler(cfg) is dw.pool()
    finally:
        dw.set_pool(None)
    monkeypatch.setattr(dw, "geometry", lambda cfg: None)
    assert dw.setup_scheduler(cfg) is None and dw.pool() is None


# -- offload host cap ---------------------------------------------------------


def test_offload_lookup_gets_the_host_cap():
    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    cap = TPURaidenOffloadingScheduler._draft_window_host_cap
    req = types.SimpleNamespace(
        num_prompt_tokens=60 * 128, block_hashes=[f"h{i}" for i in range(60)]
    )
    assert cap(None, req, 0, (), {}) == ((), {})  # knob off
    dw.set_pool(dw.DraftWindowPool(_geom()))
    try:
        assert cap(None, req, 0, (), {}) == ((), {"max_num_new_tokens": 24 * 128})
        assert cap(None, req, 0, (100,), {}) == ((100,), {})
        assert cap(None, req, 0, (None,), {}) == ((24 * 128,), {})
        assert cap(None, req, 0, (), {"max_num_new_tokens": 9999}) == (
            (),
            {"max_num_new_tokens": 24 * 128},
        )
    finally:
        dw.set_pool(None)


# -- the per-step channel -----------------------------------------------------


def test_bind_applies_the_step_updates_on_the_draft_stage():
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import TPUConnector

    g = _geom()
    conn = object.__new__(TPUConnector)
    meta = TPUConnectorMetadata()
    assert meta.draft_window_updates is None  # knob off: no field payload
    conn.bind_connector_metadata(meta)
    window = dw.WorkerDraftWindow(g, 16, ["d"])
    dw.set_worker(window)
    try:
        conn.bind_connector_metadata(
            TPUConnectorMetadata(draft_window_updates=[(3, 7), (4, dw.CLEAR)])
        )
        assert window.pack_slots([3, 4]) == [7, g.zero_slot]
        assert int(window.device_map[3]) == 7
    finally:
        dw.set_worker(None)


# -- end to end: the rows a request ships ---------------------------------------


def test_packed_rows_carry_real_draft_exactly_on_the_decode_read_range():
    """A chunked prefill of n tokens through the pool, the worker map, the
    remapped write and the slot-indexed pack: every block decode reads (whole
    1024-token pages from align_down(n_t - W + 1, 1024), n_t in {n-1, n})
    ships the draft bytes a per-block cache would hold; others ship zeros."""
    from vllm_torchtpu.offload import raiden_staging as rs

    g = _geom(window_tokens=512, align_tokens=256, max_live=1, finished=0)
    n, pool_blocks = 1900, 32
    ids = [int(b) for b in np.random.default_rng(1).permutation(31)[:15] + 1]
    pool = dw.DraftWindowPool(g)
    worker = dw.WorkerDraftWindow(g, pool_blocks, ["d"])
    for lo in (0, 700, 1400):  # chunks
        pool.note_allocation("r", n, ids[: -(-min(n, lo + 700) // 128)], lo)
    worker.apply(pool.drain_updates())
    page = (128, 1, 4, 128)
    rng = np.random.default_rng(2)
    full = rng.integers(0, 256, (pool_blocks, *page), dtype=np.uint8)
    side = np.zeros((g.num_pages, *page), np.uint8)
    for b in ids:  # the remapped write lands each window page in its slot
        if pool.slot(b) is not None:
            side[pool.slot(b)] = full[b]
    main = rng.integers(0, 256, (pool_blocks, 16, 4, 512), dtype=np.uint8)
    geoms = lambda ps: tuple(  # noqa: E731
        rs.PoolGeometry(p.shape, str(p.dtype), 1) for p in ps
    )
    lay = rs.StagingLayout(
        num_blocks=pool_blocks,
        rows=16,
        pools=geoms([main, side]),
        slot_pools=(1,),
        num_slot_pages=g.num_pages,
    )
    pack = rs.make_pack_fn(lay)
    rows = np.arange(len(ids), dtype=np.int32)
    out = np.asarray(
        pack(
            jnp.zeros(lay.staging_shape, jnp.int8),
            [jnp.asarray(main), jnp.asarray(side)],
            np.array(ids, np.int32),
            rows,
            np.array(worker.pack_slots(ids), np.int32),
        )
    ).view(np.uint8)
    out = out.reshape(16, -1)
    off, size = lay.offsets[1], lay.page_bytes[1]
    read = set()
    for n_t in (n - 1, n):
        first = (n_t - 512 + 1) // 256 * 256 // 128
        read |= set(range(first, -(-n_t // 128)))
    for idx, b in enumerate(ids):
        got = out[idx, off : off + size]
        if idx in read:
            np.testing.assert_array_equal(got, full[b].reshape(-1))
        if idx not in g.window_blocks(n):
            assert not got.any()
    assert read <= set(g.window_blocks(n))


def test_worker_refuses_slots_past_its_side_caches():
    """A scheduler pool larger than the worker's side caches (mismatched
    geometry) fails on the host at `apply`, not as a DMA bounds halt."""
    g = dw.DraftWindowGeometry(
        window_tokens=512, block_tokens=128, align_tokens=128, max_live=1, finished=1
    )
    window = dw.WorkerDraftWindow(g, 16, ["d"])
    window.apply([(3, g.num_slots - 1)])
    assert window.pack_slots([3]) == [g.num_slots - 1]
    with pytest.raises(RuntimeError, match="side slots"):
        window.apply([(4, g.num_slots)])
