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
"""pp_draft_kv_window: window geometry, the scheduler's side pool, the draft
stage's slot map, KV sizing and the remapped head-major draft write (CPU)."""

import types

import numpy as np
import pytest
import torch

from vllm_torchtpu.core import draft_window as dw
from vllm_torchtpu.platforms import pp_validation

ARCH = "MiniMaxM3SparseForConditionalGeneration"


def _geom(**kw):
    args = dict(
        window_tokens=4096, block_tokens=128, align_tokens=1024, max_live=4, finished=2
    )
    args.update(kw)
    return dw.DraftWindowGeometry(**args)


# -- geometry -----------------------------------------------------------------


def test_window_covers_every_decode_read_and_bounds_the_blocks():
    g = _geom()
    assert g.max_window_blocks == 40
    longest = 0
    for n in range(1, 20000, 7):
        win = g.window_blocks(n)
        longest = max(longest, len(win))
        for n_t in (n - 1, n):
            if n_t <= 0:
                continue
            # Decode loads whole decode pages from the one holding the
            # window's first token up to its cache length (>= n_t).
            first = max(0, (n_t - g.window_tokens + 1)) // 1024 * 1024
            assert first // 128 >= win.start
            assert -(-n_t // 128) <= win.stop
    assert longest == g.max_window_blocks
    assert g.num_slots == 6 * 40
    assert (g.zero_slot, g.dump_slot, g.num_pages) == (240, 241, 242)


def test_geometry_rejects_bad_values():
    with pytest.raises(ValueError, match="multiple"):
        _geom(align_tokens=1000)
    with pytest.raises(ValueError, match="positive"):
        _geom(window_tokens=0)


def _kv_transfer(multi):
    raiden = {"destination_decode_context_parallel_size": 8}
    if not multi:
        return types.SimpleNamespace(
            kv_connector="TPURaidenConnector", kv_connector_extra_config=raiden
        )
    # The served P: Raiden under TPUMultiConnector next to the offload
    # connector; the workers see only this top-level config.
    return types.SimpleNamespace(
        kv_connector="TPUMultiConnector",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "TPURaidenOffloadingConnector",
                    "kv_connector_extra_config": {},
                },
                {
                    "kv_connector": "TPURaidenConnector",
                    "kv_connector_extra_config": raiden,
                },
            ]
        },
    )


def _config(
    window=7, profile="agentx-disagg-prefill-pp", sliding=4096, pp=8, multi=False
):
    return types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(pipeline_parallel_size=pp),
        cache_config=types.SimpleNamespace(block_size=128),
        scheduler_config=types.SimpleNamespace(max_num_seqs=16),
        speculative_config=types.SimpleNamespace(
            draft_model_config=types.SimpleNamespace(
                hf_config=types.SimpleNamespace(sliding_window=sliding)
            )
        ),
        kv_transfer_config=_kv_transfer(multi),
        model_config=types.SimpleNamespace(architectures=[ARCH]),
        additional_config={"model_plan": {"profile": profile}},
    )


def test_knob_registration_and_geometry(monkeypatch):
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.tpu_connector._raiden_dst_shards",
        lambda: 8,
    )
    monkeypatch.setattr(pp_validation, "_PP_DRAFT_KV_WINDOW", {})
    cfg = _config(profile="agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-dw")
    assert pp_validation.pp_draft_kv_window(cfg) == 0  # nothing registered
    assert dw.geometry(cfg) is None
    pp_validation.register_pp_draft_kv_window(
        "vllm_torchtpu.models.minimax_m3.experimental.pp:draft_kv_window", ARCH
    )
    assert pp_validation.pp_draft_kv_window(cfg) == 128
    g = dw.geometry(cfg)
    assert (g.window_tokens, g.align_tokens, g.max_live, g.finished) == (
        4096,
        1024,
        16,
        128,
    )
    # Under TPUMultiConnector (the workers' top-level config) the destination
    # DCP comes from the Raiden child: same geometry as the scheduler's.
    gm = dw.geometry(
        _config(
            profile="agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-dw",
            multi=True,
        )
    )
    assert gm == g and gm.max_window_blocks == 40
    # Off in every other profile, and on single-stage engines.
    assert pp_validation.pp_draft_kv_window(_config()) == 0
    assert dw.geometry(_config()) is None
    assert (
        pp_validation.pp_draft_kv_window(
            _config(
                profile="agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-dw", pp=1
            )
        )
        == 0
    )
    with pytest.raises(ValueError, match="sliding"):
        dw.geometry(
            _config(
                profile="agentx-disagg-prefill-r1-c-r5-pp8-s1-pv-s18kx-psd-cs-dw",
                sliding=None,
            )
        )


# -- scheduler pool -----------------------------------------------------------


def test_allocation_pins_window_blocks_only():
    g = _geom()
    pool = dw.DraftWindowPool(g)
    n = 6000  # window = blocks [1, 47): start align_down(1904, 1024) = 1024
    blocks = list(range(100, 147))
    assert g.window_blocks(n) == range(8, 47)
    # First chunk: tokens [0, 2048) -> blocks 0..15 written.
    pool.note_allocation("a", n, blocks[:16], 0)
    assert [pool.is_valid(b) for b in blocks[:16]] == [False] * 8 + [True] * 8
    # Second chunk to the end.
    pool.note_allocation("a", n, blocks, 2048)
    assert all(pool.is_valid(b) for b in blocks[8:])
    assert pool.num_mapped == 39
    ups = pool.drain_updates()
    assert len(ups) == 39 and all(s >= 0 for _, s in ups)
    assert pool.drain_updates() == []
    # Live slots are never evicted.
    small = dw.DraftWindowPool(_geom(max_live=1, finished=1))  # 80 slots
    small.note_allocation("a", n, blocks, 0)
    small.note_allocation("b", 4096 * 3, list(range(300, 396)), 0)
    with pytest.raises(dw.DraftWindowExhausted):
        small.note_allocation("c", 4096 * 3, list(range(500, 596)), 0)


def test_release_keeps_finished_window_until_lru_eviction():
    g = _geom(max_live=1, finished=1)  # 80 slots
    pool = dw.DraftWindowPool(g)
    a = list(range(0, 40))
    pool.note_allocation("a", 40 * 128, a, 0)
    pool.release("a")
    assert pool.num_mapped == 32 and pool.num_free == 80
    # A later request hitting a's blocks re-pins them (no rewrite).
    pool.note_allocation("b", 40 * 128 + 50, a + [77], 40 * 128)
    assert all(pool.is_valid(x) for x in a[8:]) and pool.is_valid(77)
    pool.release("b")
    pool.drain_updates()
    # Two fresh windows evict the oldest unpinned slots (LRU) first.
    pool.note_allocation("c", 40 * 128, list(range(1000, 1040)), 0)
    pool.note_allocation("d", 40 * 128, list(range(2000, 2040)), 0)
    assert pool.evictions > 0
    ups = dict(pool.drain_updates())
    assert any(ups.get(x) == dw.CLEAR for x in a)
    assert pool.num_mapped == 80


def test_rewrite_outside_window_clears_stale_slot():
    pool = dw.DraftWindowPool(_geom())
    pool.note_allocation("a", 1000, [7, 8, 9, 10, 11, 12, 13, 14], 0)
    pool.release("a")
    pool.drain_updates()
    # Block 7 reallocated to a long request, outside its window: cleared.
    blocks = list(range(50, 90))
    blocks[0] = 7
    pool.note_allocation("b", 40 * 128, blocks, 0)
    assert not pool.is_valid(7)
    assert dict(pool.drain_updates())[7] == dw.CLEAR


# -- worker map ---------------------------------------------------------------


def test_worker_map_apply_pack_unpack_remap():
    g = _geom()
    w = dw.WorkerDraftWindow(g, 64, ["draft.0"])
    w.apply([(3, 5), (4, 9)])
    w.apply([(4, dw.CLEAR)])
    assert w.pack_slots([3, 4, 0]) == [5, g.zero_slot, g.zero_slot]
    assert w.unpack_slots([3, 4]) == [5, g.dump_slot]
    tables = torch.tensor([[3, 4], [0, 3]], dtype=torch.int32)
    out = w.remap(tables)
    assert out.dtype == torch.int32
    assert out.tolist() == [[5, g.dump_slot], [g.dump_slot, 5]]
    assert w.pages("draft.0", 64) == g.num_pages and w.pages("x", 64) == 64
    dw.set_worker(w)
    try:
        assert dw.write_tables(tables, "x") is tables
        assert dw.write_tables(tables, "draft.0").tolist() == out.tolist()
    finally:
        dw.set_worker(None)
    assert dw.write_tables(tables, "draft.0") is tables


# -- KV sizing ----------------------------------------------------------------


def _spec(page):
    return types.SimpleNamespace(
        page_size_bytes=page, get_block_stride_alignment=lambda: 1
    )


def test_scaled_budget_grows_the_draft_stage_pool():
    """Toy PP7: 4 main layers (78336 B) + 5 draft layers (131072 B)."""
    g = _geom(max_live=8, finished=8)
    specs = {f"m{i}": _spec(78336) for i in range(4)}
    specs |= {f"d{i}": _spec(131072) for i in range(5)}
    draft = {f"d{i}" for i in range(5)}
    avail = 30 << 30
    total = sum(s.page_size_bytes for s in specs.values())
    main = 4 * 78336
    before = avail // total
    scaled = dw.scaled_available(avail, specs, draft, g)
    after = scaled // total  # vLLM's num_blocks
    side = g.num_pages * 5 * 131072
    assert after * main + side <= avail
    assert after == (avail - side) // main
    assert after / before == pytest.approx(
        total / main * (avail - side) / avail, rel=1e-3
    )
    assert after / before > 3.0
    # Knob off / no draft layers on this stage: unchanged.
    assert dw.scaled_available(avail, specs, set(), g) == avail
    with pytest.raises(ValueError, match="side caches"):
        dw.scaled_available(side - 1, specs, draft, g)


def test_cover_check_skips_side_caches():
    from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheTensor

    from vllm_torchtpu.runner.kv_cache_manager import check_kv_caches_cover_block_ids

    spec = FullAttentionSpec(
        block_size=128, num_kv_heads=4, head_size=128, dtype=torch.bfloat16
    )
    tensors = [
        KVCacheTensor(
            size=1, layers=["main", "draft"], layer_stride=1, block_stride=1, offset=0
        )
    ]
    caches = {"main": torch.zeros(10, 1), "draft": torch.zeros(4, 1)}
    with pytest.raises(ValueError, match="draft"):
        check_kv_caches_cover_block_ids(caches, tensors, 10, lambda _: spec)
    check_kv_caches_cover_block_ids(caches, tensors, 10, lambda _: spec, skip={"draft"})


def test_worker_budget_hook(monkeypatch):
    from vllm_torchtpu.worker.tpu_worker import TPUWorker

    g = _geom()
    specs = {"m": _spec(1000), "d": _spec(500)}
    runner = types.SimpleNamespace(get_kv_cache_spec=lambda: specs)
    worker = types.SimpleNamespace(model_runner=runner)
    monkeypatch.setattr(dw, "runner_geometry", lambda r: None)
    assert TPUWorker._draft_window_available(worker, 10**9) == 10**9
    monkeypatch.setattr(dw, "runner_geometry", lambda r: (g, {"d"}))
    got = TPUWorker._draft_window_available(worker, 10**9)
    assert got == (10**9 - g.num_pages * 500) * 1500 // 1000


# -- remapped draft write -----------------------------------------------------


def test_remapped_head_major_write_matches_full_cache():
    """The draft write through the slot map puts each window block's page in
    its slot byte for byte, and nothing else in any slot (interpret)."""
    import jax
    import jax.numpy as jnp

    from vllm_torchtpu.models.minimax_m3.experimental.kernels import (
        draft_kv_head_major as hm,
    )

    heads, page, dim = 4, 128, 128
    shape = (page, 2, 4, dim)  # fp8: 2 words of 4 entries per token-head
    n = 1500
    pool_blocks = 24
    ids = np.random.default_rng(0).permutation(np.arange(1, pool_blocks))[:12]
    table = np.zeros((2, 16), np.int32)
    table[0, :12] = ids
    key = jax.random.normal(jax.random.key(0), (n, heads, dim))
    val = jax.random.normal(jax.random.key(1), (n, heads, dim))
    seq_lens = jnp.array([n, 0], jnp.int32)
    cu = jnp.array([0, n, n], jnp.int32)
    full = hm.write_head_major(
        jnp.zeros((pool_blocks, *shape), jnp.float8_e4m3fn),
        key,
        val,
        seq_lens,
        jnp.asarray(table),
        cu,
        interpret=True,
    )
    g = _geom(window_tokens=512, align_tokens=256, max_live=1, finished=0)
    pool = dw.DraftWindowPool(g)
    pool.note_allocation("r", n, [int(b) for b in ids], 0)
    w = dw.WorkerDraftWindow(g, pool_blocks, ["d"])
    w.apply(pool.drain_updates())
    remapped = w.remap(torch.from_numpy(table)).numpy()
    side = hm.write_head_major(
        jnp.zeros((g.num_pages, *shape), jnp.float8_e4m3fn),
        key,
        val,
        seq_lens,
        jnp.asarray(remapped),
        cu,
        interpret=True,
    )
    as_bytes = lambda x: np.asarray(x).view(np.uint8)  # noqa: E731
    win = g.window_blocks(n)
    assert list(win) == list(range(6, 12))
    for idx in range(12):
        slot = pool.slot(int(ids[idx]))
        if idx in win:
            np.testing.assert_array_equal(
                as_bytes(side[slot]), as_bytes(full[int(ids[idx])])
            )
        else:
            assert slot is None
    assert not as_bytes(side[g.zero_slot]).any()


def test_head_major_write_op_builds():
    """Deviceless: the remapped write's jax_op constructs (torch_tpu)."""
    pytest.importorskip("torch_tpu")
    from vllm_torchtpu.models.minimax_m3.experimental.ops import draft_kv

    draft_kv.get_head_major_write_op.cache_clear()
    op = draft_kv.get_head_major_write_op(1.0, 1.0)
    assert callable(op)


# -- host-tier validity -------------------------------------------------------


def test_store_records_host_validity_and_holds_slots():
    g = _geom(max_live=1, finished=1)  # 80 slots
    pool = dw.DraftWindowPool(g)
    a = list(range(0, 40))  # n = 5120: window blocks 8..39
    pool.note_allocation("a", 40 * 128, a, 0)
    pool.note_store("j1", [(b, f"h{b}") for b in a])
    assert not pool.host_has_draft("h3")  # outside the window: no draft
    assert pool.host_has_draft("h20")
    assert pool.store_jobs() == ["j1"]
    pool.release("a")
    # Fresh windows evict unheld slots first: a's held slots survive while
    # free/unheld ones last...
    pool.note_allocation("b", 40 * 128, list(range(100, 140)), 0)
    assert all(pool.is_valid(b) for b in a[8:]) and pool.store_invalidations == 0
    # ... then a held one goes, and its hash turns invalid.
    pool.note_allocation("c", 40 * 128 + 128, list(range(200, 241)), 0)
    lost = [b for b in a[8:] if not pool.is_valid(b)]
    assert lost and pool.store_invalidations == len(lost)
    assert all(not pool.host_has_draft(f"h{b}") for b in lost)
    pool.store_done("j1")
    assert pool.store_jobs() == []


def test_rewrite_of_a_held_block_invalidates_its_store():
    pool = dw.DraftWindowPool(_geom())
    pool.note_allocation("a", 1000, list(range(8)), 0)
    pool.note_store("j", [(5, "h5"), (6, None)])
    pool.release("a")
    assert pool.host_has_draft("h5")
    # Block 5 reallocated inside another request's window: same slot, new
    # content, so the pending store may pack the new bytes.
    pool.note_allocation("b", 700, [5, 9, 10, 11, 12, 13], 0)
    assert pool.is_valid(5) and not pool.host_has_draft("h5")
    assert pool.store_jobs() == []
    pool.store_done("j")  # no-op


def test_host_valid_is_bounded(monkeypatch):
    monkeypatch.setattr(dw, "HOST_VALID_MAX", 3)
    pool = dw.DraftWindowPool(_geom())
    pool.note_allocation("a", 1000, list(range(8)), 0)
    pool.note_store("j", [(b, b) for b in range(8)])
    assert list(pool.host_valid) == [5, 6, 7]


def test_offload_scheduler_records_stores_by_block_hash():
    from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

    from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler

    pool = dw.DraftWindowPool(_geom())
    pool.note_allocation("a", 1000, list(range(8)), 0)
    blocks = [types.SimpleNamespace(block_hash=None) for _ in range(10)]
    for b in range(8):
        blocks[b].block_hash = make_block_hash_with_group_id(bytes([b]) * 32, 0)
    sched = types.SimpleNamespace(
        _block_pool=types.SimpleNamespace(blocks=blocks), _jobs={7: object()}
    )
    meta = types.SimpleNamespace(
        store_jobs={
            7: types.SimpleNamespace(
                src_spec=types.SimpleNamespace(block_ids=np.array([2, 3, 9]))
            )
        }
    )
    dw.set_pool(pool)
    try:
        TPURaidenOffloadingScheduler._draft_window_note_stores(sched, meta)
        assert pool.host_has_draft(bytes([2]) * 32)
        assert pool.store_jobs() == [7]
        TPURaidenOffloadingScheduler._draft_window_stores_done(sched)
        assert pool.store_jobs() == [7]  # still tracked by vLLM
        sched._jobs.clear()
        TPURaidenOffloadingScheduler._draft_window_stores_done(sched)
        assert pool.store_jobs() == []
    finally:
        dw.set_pool(None)
    # Knob off: nothing recorded, no error.
    TPURaidenOffloadingScheduler._draft_window_note_stores(sched, meta)
