# Copyright 2026 Google LLC
"""Unit tests for dw1024v17: d1d2 packed target/draft + s4fix6 deferred
verdict + s1-f1 priority submit queue + rw8 prefill profile."""

from types import SimpleNamespace

import torch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import draft_packed, owned_packed
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    PoolEntry,
    PoolManifest,
)
from vllm_torchtpu.models.minimax_m3.experimental.profiles import PROFILES


def test_prepend_bytes_pool_keeps_storage_index_zero_on_pp7_with_draft():
    """PP7 carries 5 draft storages while PP0-6 carry 0. `prepend_bytes_pool`
    must place TAG_MM3_OWN_PACKED at storage_index=0 on BOTH stages so the
    native controller sees identical source geometry across all PP ranks."""
    row_bytes = 626688
    rows = 128
    packed_tensor = torch.zeros((rows, row_bytes // 128, 128), dtype=torch.int8)
    draft_tensors = [torch.zeros((16, 64, 128), dtype=torch.int8) for _ in range(5)]

    pp0_manifest = PoolManifest(binding="pp0", storages=[], pools=[])
    pp7_manifest = PoolManifest(
        binding="pp7",
        storages=list(draft_tensors),
        pools=[
            PoolEntry(
                tag=f"mm3.draft.l{60 + i}.o0",
                layer_name=f"draft.l{60 + i}",
                storage_index=i,
                base_offset_bytes=0,
                block_stride_bytes=64 * 128,
                num_blocks=16,
                regions=(),
                dtype_tag="int8",
            )
            for i in range(5)
        ],
    )

    out_pp0 = owned_packed.prepend_bytes_pool(
        pp0_manifest, tensor=packed_tensor, rows=rows, row_bytes=row_bytes
    )
    out_pp7 = owned_packed.prepend_bytes_pool(
        pp7_manifest, tensor=packed_tensor, rows=rows, row_bytes=row_bytes
    )

    p0 = [p for p in out_pp0.pools if p.tag == owned_packed.TAG_MM3_OWN_PACKED][0]
    p7 = [p for p in out_pp7.pools if p.tag == owned_packed.TAG_MM3_OWN_PACKED][0]
    assert p0.storage_index == 0
    assert p7.storage_index == 0
    assert p0.block_stride_bytes == p7.block_stride_bytes == row_bytes
    assert p0.num_blocks == p7.num_blocks == rows
    # Draft pools shifted cleanly by +1
    draft_pools = [p for p in out_pp7.pools if p.tag.startswith("mm3.draft.")]
    assert [p.storage_index for p in draft_pools] == [1, 2, 3, 4, 5]

    # Negative control: append_bytes_pool would have placed PP7 at storage_index=5.
    bad_pp7 = owned_packed.append_bytes_pool(
        pp7_manifest, tensor=packed_tensor, rows=rows, row_bytes=row_bytes
    )
    p7_bad = [p for p in bad_pp7.pools if p.tag == owned_packed.TAG_MM3_OWN_PACKED][0]
    assert p7_bad.storage_index == 5


def test_landing_split_budget_1024_doubles_inflight_chunks():
    """With stage3_target_packed_rows=1024, landing_split picks k=7 (~966-1000
    rows = 7.5+ chunks) instead of k=14 (~483 rows = 3.7 chunks at default)."""
    row_bytes = 4702208
    k_default = owned_packed.landing_split(row_bytes, 6762, 640)
    k_1024 = owned_packed.landing_split(row_bytes, 6762, 1024)
    assert k_default == 14
    assert 6762 // k_default == 483
    assert k_1024 == 7
    assert 6762 // k_1024 == 966


def test_s4fix6_multi_batch_out_of_order_prefix_skip_resolves_to_skip():
    """Simulates chatcmpl-23a53ca6: c6 cancel arrives in probe batch 1 while
    c0..c5 have not been probed yet; s4fix6 defers the verdict instead of
    killing c7..c19, and when probe batch 2 reports c0..c5 cancelled, resolves
    to 'skip' keeping tail c19 alive."""
    import importlib.util
    from pathlib import Path

    mod_path = Path(__file__).with_name("test_stage3_prefix_skip_and_watchdog.py")
    spec = importlib.util.spec_from_file_location("_stage3_test_helpers", mod_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    _make_worker = mod._make_worker

    w, base, facade, _ = _make_worker(num_chunks=5)
    # Batch 1: only c3.own-t probed cancelled; c0..c2 still unprobed.
    pid_c3 = f"{base}.c3.own-t"
    w._apply_stage3_registry_statuses(
        [(pid_c3, w._stage3_registered_sends[pid_c3].uuid)],
        [tc._STAGE3_REGISTRY_STATUS_CANCELLED],
    )
    assert base not in w._stage3_shadow_dead
    assert facade.cancelled == []
    assert pid_c3 in w._stage3_verdict_pending
    # Lower parts expedited to immediate probe (next_probe == 0.0)
    assert w._stage3_status_probe_next[f"{base}.c0.own-t"] == 0.0

    # Batch 2: c0..c2 all report cancelled -> verdict resolves to "skip".
    lower = [f"{base}.c{k}.{s}" for k in (0, 1, 2) for s in ("own-t", "own-d")]
    w._apply_stage3_registry_statuses(
        [(pid, w._stage3_registered_sends[pid].uuid) for pid in lower],
        [tc._STAGE3_REGISTRY_STATUS_CANCELLED] * len(lower),
    )
    assert pid_c3 not in w._stage3_verdict_pending
    assert base not in w._stage3_shadow_dead
    assert facade.cancelled == []
    assert f"{base}.c4.own-t" not in w._stage3_send_outcomes


def test_s1f1_priority_submit_queue_and_config_parsers():
    """_Stage3PrioritySubmitQueue serves probe_ready=True items before first
    attempts, while keeping FIFO within each lane."""
    q = tc._Stage3PrioritySubmitQueue()
    t1 = SimpleNamespace(name="first1", pending=SimpleNamespace(probe_ready=False))
    t2 = SimpleNamespace(name="first2", pending=SimpleNamespace(probe_ready=False))
    r1 = SimpleNamespace(name="ready1", pending=SimpleNamespace(probe_ready=True))
    r2 = SimpleNamespace(name="ready2", pending=SimpleNamespace(probe_ready=True))
    q.put(t1)
    q.put(t2)
    q.put(r1)
    q.put(r2)
    assert [q.get().name for _ in range(4)] == ["ready1", "ready2", "first1", "first2"]

    cfg = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector="TPURaidenConnector",
            kv_connector_extra_config={
                "stage3_submit_workers": 8,
                "stage3_parked_status_probe": True,
                "stage3_target_packed": True,
                "stage3_target_packed_rows": 1024,
                "stage3_draft_packed": True,
                "owned_shadow_slots": 32,
                "owned_shadow_flat": True,
            },
        )
    )
    assert tc._stage3_submit_workers(cfg) == 8
    assert tc._stage3_parked_status_probe(cfg) is True
    assert tc._stage3_target_packed_enabled(cfg) is True
    assert tc._stage3_draft_packed_enabled(cfg) is True
    assert owned_packed.parse_stage3_target_packed_rows(
        cfg.kv_transfer_config.kv_connector_extra_config
    ) == 1024
    assert draft_packed.parse_stage3_draft_packed(
        cfg.kv_transfer_config.kv_connector_extra_config
    ) is True


def test_rw8_prefill_profile_registered():
    assert "agentx-disagg-prefill-r24a-dw1024-rw8" in PROFILES
    assert PROFILES["agentx-disagg-prefill-r24a-dw1024-rw8"]["pp_stage3_register_workers"] == ("8",)


def test_decode_drop_per_layer_draft_pools_under_draft_packed():
    """When both stage3_target_packed and stage3_draft_packed are active on
    Decode, dropping per-layer TAG_MM3_DRAFT pools alongside target pools
    leaves ONLY TAG_MM3_DRAFT_PACKED + TAG_MM3_OWN_PACKED (2 storages, zero
    reshaped draft slab views) while preserving all original pools in
    _stage3_target_fp_manifest."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import class_tag

    t_target = torch.zeros((16, 32, 128), dtype=torch.int8)
    # Reshaped draft slab view that newer tpu_sync KVCacheManager rejects:
    slab_raw = torch.zeros((128, 32, 1, 4, 128), dtype=torch.int8)
    slab_view = slab_raw.view(16, 8, 32, 1, 4, 128)
    packed_draft = torch.zeros((16, 2, 5, 16, 4, 128), dtype=torch.int8)
    packed_target = torch.zeros((16, 32, 128), dtype=torch.int8)

    manifest = PoolManifest(
        binding="decode",
        storages=[t_target, slab_view, packed_draft],
        pools=[
            PoolEntry(
                tag="mm3.kv.l0",
                layer_name="l0",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=4096,
                num_blocks=16,
                regions=(),
                dtype_tag="int8",
            ),
            PoolEntry(
                tag="mm3.draft.l60.o0",
                layer_name="draft.l60",
                storage_index=1,
                base_offset_bytes=0,
                block_stride_bytes=16384,
                num_blocks=128,
                regions=(),
                dtype_tag="int8",
            ),
            PoolEntry(
                tag="mm3.draft.l60.o1",
                layer_name="draft.l60",
                storage_index=1,
                base_offset_bytes=0,
                block_stride_bytes=16384,
                num_blocks=128,
                regions=(),
                dtype_tag="int8",
            ),
            PoolEntry(
                tag=rpm.TAG_MM3_DRAFT_PACKED,
                layer_name="minimax_m3.draft_packed",
                storage_index=2,
                base_offset_bytes=0,
                block_stride_bytes=81920,
                num_blocks=16,
                regions=(),
                dtype_tag="int8",
            ),
        ],
    )
    target_idx = [0]
    drop_indices = list(target_idx) + [
        i for i, p in enumerate(manifest.pools) if class_tag(p.tag) == rpm.TAG_MM3_DRAFT
    ]
    kept_manifest, kept = owned_packed.drop_pools(manifest, drop_indices)
    out = owned_packed.append_bytes_pool(
        kept_manifest, tensor=packed_target, rows=16, row_bytes=4096
    )
    assert kept == [2]
    assert [p.tag for p in out.pools] == [
        rpm.TAG_MM3_DRAFT_PACKED,
        owned_packed.TAG_MM3_OWN_PACKED,
    ]
    assert [p.storage_index for p in out.pools] == [0, 1]
    assert len(out.storages) == 2
    assert out.storages[0] is packed_draft
    assert out.storages[1] is packed_target
    # Original manifest (saved as _stage3_target_fp_manifest) is completely untouched.
    assert len(manifest.pools) == 4


def test_dw1024v19_decode_target_landing_full_mirror_preserves_draft_leases():
    """Under stage3_target_packed on Decode, TargetLanding (TAG_MM3_OWN_PACKED)
    splits each logical page across `split` native blocks (e.g. 14 -> 1792
    blocks/chunk > 1024 bounded arena). Reporting hint=0 for Decode
    TargetLanding keeps it on identity full host mirror (~2.26 GiB/shard, zero
    lease limits) while preserving leases=8 on TAG_MM3_DRAFT_PACKED.
    Negative control: Prefill (is_producer=True) stays bounded (hint > 0)."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    manifest = PoolManifest(
        binding="decode",
        storages=[
            torch.zeros((7226, 4), dtype=torch.int8),
            torch.zeros((7226, 4), dtype=torch.int8),
        ],
        pools=[
            PoolEntry(
                tag=rpm.TAG_MM3_DRAFT_PACKED,
                layer_name="minimax_m3.draft_packed",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=2949120,
                num_blocks=7226,
                regions=(),
                dtype_tag="int8",
            ),
            PoolEntry(
                tag=owned_packed.TAG_MM3_OWN_PACKED,
                layer_name="minimax_m3.own_packed_target",
                storage_index=1,
                base_offset_bytes=0,
                block_stride_bytes=335872,
                num_blocks=7226,
                regions=(),
                dtype_tag="int8",
            ),
        ],
    )
    decode_w = object.__new__(tc.TPURaidenConnectorWorker)
    decode_w.is_producer = False
    decode_w._stage3_owned_slabs = 0
    decode_w._stage3_target_landing = owned_packed.TargetLanding(516)
    decode_w._stage3_target_split = 14
    decode_w._max_request_blocks = lambda: 8192
    decode_w.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={})
    )

    hints = decode_w._raiden_staging_blocks_per_pool(manifest, kv_cache_groups=())
    assert hints == [8192, 0]
    capped = tc._cap_stage3_lease_hints(
        hints,
        [str(p.tag).startswith(rpm.MM3_TAG_PREFIX) for p in manifest.pools],
        cap=128,
        leases=8,
        request_pages=128,
    )
    assert capped == [128, 0]
    leases = tc._fit_staging_leases(8, capped, manifest.pools)
    assert leases == 8

    # Negative control: Prefill keeps TAG_MM3_OWN_PACKED bounded (split=1).
    prefill_manifest = PoolManifest(
        binding="prefill",
        storages=[torch.zeros((4128, 4), dtype=torch.int8)],
        pools=[
            PoolEntry(
                tag=owned_packed.TAG_MM3_OWN_PACKED,
                layer_name="minimax_m3.own_packed_target",
                storage_index=0,
                base_offset_bytes=0,
                block_stride_bytes=626688,
                num_blocks=4128,
                regions=(),
                dtype_tag="int8",
            ),
        ],
    )
    prefill_w = object.__new__(tc.TPURaidenConnectorWorker)
    prefill_w.is_producer = True
    prefill_w._stage3_owned_slabs = 0
    prefill_w._stage3_target_landing = None
    prefill_w._stage3_target_split = 1
    prefill_w._max_request_blocks = lambda: 8192
    prefill_w.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(kv_connector_extra_config={})
    )
    assert prefill_w._raiden_staging_blocks_per_pool(
        prefill_manifest, kv_cache_groups=()
    ) == [8192]


def test_dw1024v19_unchunked_loads_paced_by_target_landing():
    """Unchunked request-owned loads (parent='') wait in _stage3_owned_chunk_queue
    when TargetLanding is busy instead of crashing TargetLanding.take(), dispatch
    cleanly once rows free without leaking into _stage3_chunk_inflight, and
    clean up on abort or oversize."""
    w = object.__new__(tc.TPURaidenConnectorWorker)
    w.tp_rank = 0
    w._stage3_pull_park_exempt = False
    w._stage3_chunk_inflight = {}
    w._stage3_draft_landing = None
    w._stage3_draft_landing_free = []
    w._stage3_target_landing = owned_packed.TargetLanding(140)
    w._stage3_owned_chunk_window = 2
    w._stage3_chunk_rank = {}
    w._stage3_finished_loads_pending_cleanup = set()
    w._stage3_chunked = {"parent_big": tc._Stage3ChunkedLoad(pending={"big.c0"})}
    w._load_block_ids = {}

    # Occupy 130 of 140 TargetLanding rows (leaving 10 free, reproducing j-d5c753bc).
    w._stage3_target_landing.take(
        "inflight.c0.own-t",
        list(range(130)),
        draft_part="inflight.c0.own-d",
        owner=True,
    )
    assert w._stage3_target_landing.num_free() == 10

    meta_short = SimpleNamespace(
        source_req_id="src-short",
        uuid=1001,
        local_block_ids=list(range(61)),
        src_controller_address="10.0.0.1:28000",
    )
    meta_big = SimpleNamespace(
        source_req_id="src-big.c0",
        uuid=2001,
        local_block_ids=list(range(128)),
        src_controller_address="10.0.0.1:28000",
    )
    meta_abort = SimpleNamespace(
        source_req_id="src-abort",
        uuid=3001,
        local_block_ids=list(range(20)),
        src_controller_address="10.0.0.1:28000",
    )
    meta_oversize = SimpleNamespace(
        source_req_id="src-huge",
        uuid=4001,
        local_block_ids=list(range(200)),
        src_controller_address="10.0.0.1:28000",
    )
    w._stage3_owned_chunk_queue = [
        tc._Stage3QueuedChunk("dst-short", "", meta_short, "10.0.0.2:28000", None),
        tc._Stage3QueuedChunk("big.c0", "parent_big", meta_big, "10.0.0.2:28000", None),
        tc._Stage3QueuedChunk("dst-abort", "", meta_abort, "10.0.0.2:28000", None),
        tc._Stage3QueuedChunk("dst-huge", "", meta_oversize, "10.0.0.2:28000", None),
    ]
    w._stage3_finished_loads_pending_cleanup.add("dst-abort")

    dispatch, drop = w._plan_stage3_owned_chunks()
    # Short (61) & big (128) wait safely; aborted & oversized drop cleanly.
    assert dispatch == []
    assert drop == [("dst-abort", False), ("dst-huge", True)]

    # Now free the 130 rows and pump via _pump_stage3_owned_chunks.
    w._stage3_target_landing.finish("inflight.c0.own-t", None)
    w._stage3_target_landing.free_common({"inflight.c0.own-t"})
    assert w._stage3_target_landing.num_free() == 140

    submitted: list[str] = []
    failed_records: list[str] = []
    released: list[tuple[str, list]] = []
    w._stage3_sync_target_landing = lambda tp_group: None
    w._stage3_fetch_watchdog_expired = lambda: []
    w._submit_one_stage3_load = lambda cid, meta, **kw: submitted.append(cid)
    w._record_stage3_load_failure = lambda rid, blocks: failed_records.append(rid)
    w._stage3_release_producer_registration = (
        lambda rid, meta, keys=None, **kw: released.append((rid, list(keys or ())))
    )
    w._pump_stage3_owned_chunks()

    # dst-short (61 rows) dispatched; big.c0 (128 > remaining 79) stays queued!
    assert submitted == ["dst-short"]
    assert "dst-short" not in w._stage3_chunk_inflight
    assert [q.chunk_id for q in w._stage3_owned_chunk_queue] == ["big.c0"]
    assert failed_records == ["dst-abort", "dst-huge"]
    assert [r[0] for r in released] == ["dst-abort", "dst-huge"]
    assert all(len(r[1]) == 2 for r in released)


def test_dw1024v20_target_and_draft_landing_flush_before_fence_and_fifo_rotate(
    monkeypatch,
):
    """Both TargetLanding and draft_landing must flush deferred TPU unpack ops
    via synchronize_tensors(..., wait=False) BEFORE recording the PJRT fence,
    gate row recycling on event_is_retired, and rotate freed rows in FIFO order
    (preventing immediate DMA overwrite of just-unpacked rows)."""
    events: list[str] = []
    retired_state = {"done": False}

    def fake_sync(tensors, wait=True):
        assert wait is False
        assert len(tensors) > 0
        events.append("sync")

    def fake_record():
        events.append("fence")
        return "fake_event"

    def fake_retired(ev):
        assert ev == "fake_event"
        return retired_state["done"]

    monkeypatch.setattr(tc, "synchronize_tensors", fake_sync)
    monkeypatch.setattr(tc, "record_fence_event", fake_record)
    monkeypatch.setattr(tc, "event_is_retired", fake_retired)

    # 1. TargetLanding flush-before-fence + FIFO rotation.
    w = object.__new__(tc.TPURaidenConnectorWorker)
    w._stage3_target_landing = owned_packed.TargetLanding(10)
    w._stage3_target_unpack = SimpleNamespace(
        pools=["pool0"],
        unpack=lambda rows, pages: events.append(f"unpack:{rows}->{pages}"),
    )
    r1 = w._stage3_target_landing.take("p1.own-t", [0, 1, 2], draft_part="p1.own-d", owner=True)
    assert r1 == [7, 8, 9]
    w._stage3_finish_target_landing("p1.own-t", copy=True)
    # Exact causal ordering: unpack -> synchronize_tensors(wait=False) -> record_fence_event!
    assert events == ["unpack:[7, 8, 9]->[0, 1, 2]", "sync", "fence"]

    # While fence is NOT retired, rows MUST NOT be freed.
    w._stage3_sync_target_landing(None)
    assert w._stage3_target_landing.num_free() == 7

    # Once fence retires, rows prepend to front (FIFO), so next take gets FRESH rows [4, 5, 6].
    retired_state["done"] = True
    w._stage3_sync_target_landing(None)
    assert w._stage3_target_landing.num_free() == 10
    r2 = w._stage3_target_landing.take("p2.own-t", [3, 4, 5], draft_part="p2.own-d", owner=True)
    assert r2 == [4, 5, 6]

    # 2. draft_landing flush-before-fence + FIFO rotation.
    events.clear()
    retired_state["done"] = False
    w._stage3_draft_landing_free = list(range(10))
    w._stage3_draft_landing_rows = {"d1.own-d": ([7, 8, 9], [0, 1, 2])}
    w._stage3_draft_landing_retired = {}
    w._stage3_draft_landing_fences = {}
    w._stage3_copy_landing = lambda lr, sr: (events.append("draft_copy"), ["view0"])[1]

    w._stage3_finish_landing("d1.own-d", copy=True)
    assert events == ["draft_copy", "sync", "fence"]
    # Blocked while fence unretired:
    w._stage3_draft_landing_free = list(range(7))
    w._stage3_sync_landing(None)
    assert len(w._stage3_draft_landing_free) == 7
    # Freed to front (FIFO) once retired:
    retired_state["done"] = True
    w._stage3_sync_landing(None)
    assert w._stage3_draft_landing_free == [7, 8, 9, 0, 1, 2, 3, 4, 5, 6]


def test_dw1024v20_landing_split_640_at_7580_blocks_picks_k14():
    """With dgmu=0.902 (~7580 blocks/part > #2751's 7474 blocks) and
    stage3_target_packed_rows=640, landing_split picks k=14 (541 landing rows =
    4.23 full 16k chunks) instead of dropping to k=28 (2.1 chunks at budget=480)."""
    row_bytes = 4702208
    k_640 = owned_packed.landing_split(row_bytes, 7580, 640)
    k_480 = owned_packed.landing_split(row_bytes, 7580, 480)
    assert k_640 == 14
    assert 7580 // k_640 == 541
    assert k_480 == 28
    assert 7580 // k_480 == 270



