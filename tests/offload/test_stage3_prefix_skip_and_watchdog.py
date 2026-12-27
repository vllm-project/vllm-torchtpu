# Copyright 2026 Google LLC
"""Unit tests for Stage-3 head-prefix-skip cancel guard, 2-pass probe
application, and fetch watchdog (`tpu_connector.py`)."""

from types import MethodType, SimpleNamespace
from unittest.mock import patch

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc


class _FakeFacade:
    def __init__(self):
        self.cancelled = []

    def cancel_request_blocks_if_unclaimed(self, req_id: str, uuid: int) -> bool:
        self.cancelled.append((req_id, uuid))
        return True


def _make_worker(num_chunks: int = 5):
    base = "req-1"
    chunk_ids = [f"{base}.c{k}" for k in range(num_chunks)]
    part_ids = []
    chunk_parent = {}
    registered = {}
    for k, cid in enumerate(chunk_ids):
        for suffix in (".own-t", ".own-d"):
            pid = cid + suffix
            part_ids.append(pid)
            chunk_parent[pid] = (base, len(part_ids) - 1)
            registered[pid] = SimpleNamespace(
                uuid=1000 + len(part_ids), finish_pending=False
            )
    record = tc._Stage3ChunkedSend(
        uuid=1000,
        num_tokens=num_chunks * 16384,
        local_block_ids=[],
        chunk_ids=part_ids,
        finished=True,
    )
    facade = _FakeFacade()
    w = SimpleNamespace(
        _stage3_shadow_flat=True,
        _stage3_shadow=object(),
        _stage3_shadow_dead=set(),
        _stage3_chunk_parent=chunk_parent,
        _stage3_chunked_sends={base: record},
        _stage3_registered_sends=registered,
        _stage3_send_outcomes={},
        _stage3_terminal_cleanup=set(),
        _stage3_terminal_sends=set(),
        _stage3_reported_sends=set(),
        _stage3_status_probe_next={},
        _require_stage3_controller=lambda: (facade, None),
        _local_raiden_transfer_rank=lambda: 0,
        _stage3_skip_head_on_cancel=lambda req_id, src: None,
    )
    for name in (
        "_stage3_shadow_mark_dead",
        "_stage3_cancel_later_chunks",
        "_stage3_note_chunk_pulled",
        "_stage3_chunk_skipped_by_consumer",
        "_stage3_chunk_head_prefix_cancel",
        "_stage3_head_prefix_unknown_parts",
        "_stage3_resolve_pending_verdicts",
        "_stage3_record_producer_send_terminals",
        "_apply_stage3_registry_statuses",
    ):
        setattr(w, name, MethodType(getattr(tc.TPURaidenConnectorWorker, name), w))
    return w, base, facade, record


def test_head_prefix_cancel_out_of_order_probe_keeps_tail_alive():
    """Decode hits c0..c3 in its DRAM and cancels c0..c3, leaving c4 live.
    Even when the status probe returns keys out-of-order (c3 before c0),
    2-pass application recognizes a head-prefix skip and keeps c4 alive."""
    w, base, facade, _ = _make_worker(num_chunks=5)
    # Out-of-order probe batch: c3, c2, c1, c0 all CANCELLED; c4 still live.
    probe_ids = [
        f"{base}.c3.own-t",
        f"{base}.c3.own-d",
        f"{base}.c2.own-t",
        f"{base}.c2.own-d",
        f"{base}.c1.own-t",
        f"{base}.c1.own-d",
        f"{base}.c0.own-t",
        f"{base}.c0.own-d",
    ]
    keys = [(pid, w._stage3_registered_sends[pid].uuid) for pid in probe_ids]
    statuses = [tc._STAGE3_REGISTRY_STATUS_CANCELLED] * len(keys)
    w._apply_stage3_registry_statuses(keys, statuses)

    assert base not in w._stage3_shadow_dead
    assert facade.cancelled == []
    assert f"{base}.c4.own-t" not in w._stage3_send_outcomes
    assert f"{base}.c4.own-d" not in w._stage3_send_outcomes


def test_pulled_tail_protects_earlier_chunk_cancel_and_ttl():
    """Once Decode pulls c4, cancelling c0..c3 (or TTL expiry on c2) does NOT
    mark the request dead or cancel later chunks."""
    w, base, facade, record = _make_worker(num_chunks=5)
    w._stage3_record_producer_send_terminals([f"{base}.c4.own-t"], [])
    assert 4 in record.pulled
    assert w._stage3_chunk_skipped_by_consumer(f"{base}.c2.own-t") is True

    w._stage3_send_outcomes[f"{base}.c2.own-t"] = "cancelled"
    w._stage3_shadow_mark_dead(f"{base}.c2.own-t")
    assert base not in w._stage3_shadow_dead
    assert facade.cancelled == []


def test_real_giveup_cancelling_last_chunk_still_marks_dead():
    """Negative control: a real give-up cancels the last chunk c4 (or skips
    a middle chunk while c0 is still live) -> marks request dead and cancels
    remaining unclaimed chunks."""
    w, base, facade, _ = _make_worker(num_chunks=5)
    # Case A: middle chunk c2 cancelled while c0..c1 are NOT cancelled.
    # Under s4fix6, verdict is first deferred until c0..c1 are re-probed; once
    # c0..c1 are probed and still REGISTERED, verdict resolves to "dead".
    pid_c2 = f"{base}.c2.own-t"
    w._apply_stage3_registry_statuses(
        [(pid_c2, w._stage3_registered_sends[pid_c2].uuid)],
        [tc._STAGE3_REGISTRY_STATUS_CANCELLED],
    )
    assert base not in w._stage3_shadow_dead
    assert pid_c2 in w._stage3_verdict_pending
    lower_ids = [
        f"{base}.c{k}.{s}" for k in (0, 1) for s in ("own-t", "own-d")
    ]
    w._apply_stage3_registry_statuses(
        [(pid, w._stage3_registered_sends[pid].uuid) for pid in lower_ids],
        [tc._STAGE3_REGISTRY_STATUS_REGISTERED] * len(lower_ids),
    )
    assert base in w._stage3_shadow_dead
    assert any(r == f"{base}.c4.own-t" for r, _ in facade.cancelled)

    # Case B: all chunks including last chunk c4 cancelled -> marks dead.
    w2, base2, _, _ = _make_worker(num_chunks=3)
    all_ids = [
        f"{base2}.c{k}.{s}" for k in range(3) for s in ("own-t", "own-d")
    ]
    w2._apply_stage3_registry_statuses(
        [(pid, w2._stage3_registered_sends[pid].uuid) for pid in all_ids],
        [tc._STAGE3_REGISTRY_STATUS_CANCELLED] * len(all_ids),
    )
    assert base2 in w2._stage3_shadow_dead


def test_fetch_watchdog_expires_only_stuck_active_chunks():
    """Active in-flight chunk past timeout expires; parked/pending/fresh stay."""
    w = SimpleNamespace(
        _stage3_chunk_inflight={
            "stuck": ("addr", 0),
            "fresh": ("addr", 0),
            "pending_submit": ("addr", 0),
            "parked": ("addr", 0),
        },
        _stage3_pending_submits={"pending_submit"},
        _stage3_reattempts={"parked": object()},
        _stage3_terminal_loads=set(),
        _stage3_watchdog_seen={"stuck": 100.0, "fresh": 690.0},
    )
    w._stage3_fetch_watchdog_expired = MethodType(
        tc.TPURaidenConnectorWorker._stage3_fetch_watchdog_expired, w
    )
    with (
        patch.object(tc.dist_utils, "get_p2p_wait_pull_timeout", return_value=600.0),
        patch.object(tc.time, "time", return_value=750.0),
    ):
        expired = w._stage3_fetch_watchdog_expired()
    assert expired == ["stuck"]
    assert "stuck" not in w._stage3_watchdog_seen
    assert "fresh" in w._stage3_watchdog_seen
    assert "parked" not in w._stage3_watchdog_seen


def test_stage3fix5_empty_draft_done_on_pp_stage0_to_6_keeps_tail_alive():
    """PP8 stages 0-6 have no draft layers, so .own-d registers 0 bytes and
    immediately completes with outcome 'done' BEFORE Decode pulls or cancels
    anything. stage3fix5 ensures:
    (1) .own-d completion does NOT add the chunk to record.pulled;
    (2) cancelling c0..c3.own-t while c0..c3.own-d are 'done' still reads as
        a head-prefix skip and keeps tail c4.own-t alive;
    (3) negative control: cancelling the last chunk c4.own-t STILL marks dead."""
    w, base, facade, record = _make_worker(num_chunks=5)
    # All .own-d parts complete immediately on PP stages 0-6 before any pull.
    draft_done = [f"{base}.c{k}.own-d" for k in range(5)]
    w._stage3_record_producer_send_terminals(draft_done, [])
    assert record.pulled == set(), f".own-d must not pollute record.pulled: {record.pulled}"
    for pid in draft_done:
        assert w._stage3_send_outcomes[pid] == "done"

    # Decode hits c0..c3 in its DRAM and cancels c0..c3.own-t (out-of-order batch).
    cancel_t = [f"{base}.c{k}.own-t" for k in (3, 2, 1, 0)]
    w._apply_stage3_registry_statuses(
        [(pid, w._stage3_registered_sends[pid].uuid) for pid in cancel_t],
        [tc._STAGE3_REGISTRY_STATUS_CANCELLED] * len(cancel_t),
    )
    assert base not in w._stage3_shadow_dead
    assert facade.cancelled == []
    assert f"{base}.c4.own-t" not in w._stage3_send_outcomes

    # Negative control: if Decode now also cancels c4.own-t (full give-up),
    # request MUST be marked dead (since record.pulled is still empty).
    c4_t = f"{base}.c4.own-t"
    w._apply_stage3_registry_statuses(
        [(c4_t, w._stage3_registered_sends[c4_t].uuid)],
        [tc._STAGE3_REGISTRY_STATUS_CANCELLED],
    )
    assert base in w._stage3_shadow_dead


def test_kv_rank_oversize_policy_never_fits_and_config():
    """PartitionedBlockPool.never_fits & oversize_policy_from_config guard
    against >1-partition requests stalling DDP3 waiting scan."""
    from vllm_torchtpu.core import partitioned_block_pool as pbp
    import pytest

    cfg_default = SimpleNamespace(additional_config={})
    assert pbp.oversize_policy_from_config(cfg_default) == pbp.OVERSIZE_WAIT
    cfg_skip = SimpleNamespace(additional_config={"kv_rank_oversize_policy": "skip"})
    assert pbp.oversize_policy_from_config(cfg_skip) == pbp.OVERSIZE_SKIP
    cfg_reject = SimpleNamespace(additional_config={"kv_rank_oversize_policy": "reject"})
    assert pbp.oversize_policy_from_config(cfg_reject) == pbp.OVERSIZE_REJECT

    # Minimal stub verifying never_fits / max_tokens_per_request math.
    pool = SimpleNamespace(
        max_partition_blocks=6400,
        capacity_blocks_needed=lambda tok: -(-tok // 128),
    )
    pool.never_fits = MethodType(pbp.PartitionedBlockPool.never_fits, pool)
    pool.max_tokens_per_request = MethodType(
        pbp.PartitionedBlockPool.max_tokens_per_request, pool
    )
    assert pool.max_tokens_per_request() == 6400 * 128
    assert pool.never_fits(SimpleNamespace(num_tokens=6400 * 128)) is False
    assert pool.never_fits(SimpleNamespace(num_tokens=6400 * 128 + 1)) is False  # -1 boundary margin
    assert pool.never_fits(SimpleNamespace(num_tokens=6400 * 128 + 2)) is True
    assert pool.never_fits(SimpleNamespace(num_tokens=6400 * 128), reserve_blocks=1) is True


def test_partitioned_pool_pop_blocks_for_free_releases_owner_and_rr_balances():
    """Verifies two DDP3 cross-partition fixes in PartitionedBlockPool:
    (1) `install()` wraps `pop_blocks_for_free` so async defer_block_free
        does not leak `pool.owner` / `pool.requests[p]`;
    (2) `round_robin_tiebreak=True` normalizes partition 0's null block and
        distributes sequential requests evenly across ALL 8 partitions (p0..p7)
        instead of hammering 1 partition with 100% of writes."""
    from vllm_torchtpu.core import partitioned_block_pool as pbp
    import pytest

    pool = pbp.PartitionedBlockPool(64, False, 16, partitions=8)
    pool.round_robin_tiebreak = True
    # 24 sequential requests (assign -> allocate -> free -> release) MUST hit
    # every partition p0..p7 exactly 3 times each (including p0 with null block).
    counts = [0] * 8
    for i in range(24):
        rid = f"seq-{i}"
        with pool.for_request(rid) as p:
            counts[p] += 1
            blks = pool.get_new_blocks(2)
        pool.free_blocks(blks)
        pool.release(rid)
    assert counts == [3] * 8, f"Expected uniform [3]*8 across p0..p7, got {counts}"
    assert pool.requests == [0] * 8

    # Verify install() wraps pop_blocks_for_free and prevents owner/requests leak.
    base_pool = pbp.PartitionedBlockPool(64, False, 16, partitions=1)
    popped = []
    kvm = SimpleNamespace(
        block_pool=base_pool,
        coordinator=None,
        watermark_blocks=16,
        get_computed_blocks=lambda req: ([], 0),
        allocate_slots=lambda req, *a, **kw: None,
        free=lambda req: None,
        pop_blocks_for_free=lambda req: popped.append(req.request_id) or [],
    )
    pbp.install(kvm, partitions=8)
    req = SimpleNamespace(request_id="async-deferred-req", num_tokens=128)
    kvm.get_computed_blocks(req)
    assert req.request_id in kvm.block_pool.owner
    assert sum(kvm.block_pool.requests) == 1
    kvm.pop_blocks_for_free(req)
    assert popped == ["async-deferred-req"]
    assert req.request_id not in kvm.block_pool.owner
    assert sum(kvm.block_pool.requests) == 0


def test_partitioned_pool_tier_assign_affinity_min_tokens_and_rr_tiebreak():
    """Verifies dw1024v16 DDP3 tier_assign routing fixes:
    (1) affinity_min_tokens=4096 prevents a 256-token shared system prompt on p0
        from magnetizing cold Turn-1 requests onto p0; Turn-1 distributes evenly
        round-robin across all 8 partitions p0..p7;
    (2) real multi-turn hits (>=4096 tokens) in either HBM (`prefix_hit`) or
        local DRAM (`host_prefix_hit`) route straight back to the warm owner;
    (3) tied multi-turn hits break ties round-robin (normalizing p0 null block)."""
    from vllm_torchtpu.core import partitioned_block_pool as pbp
    import pytest

    # Config parser positive + negative controls.
    assert pbp.affinity_min_tokens_from_config(SimpleNamespace(additional_config={})) == 0
    assert (
        pbp.affinity_min_tokens_from_config(
            SimpleNamespace(additional_config={"kv_rank_prefix_affinity_min_tokens": 4096})
        )
        == 4096
    )
    with pytest.raises(ValueError, match="kv_rank_prefix_affinity_min_tokens"):
        pbp.affinity_min_tokens_from_config(
            SimpleNamespace(additional_config={"kv_rank_prefix_affinity_min_tokens": -1})
        )

    pool = pbp.PartitionedBlockPool(
        64,
        False,
        16,
        partitions=8,
        affinity_slack=4,
        affinity_min_tokens=4096,
    )
    pool.round_robin_tiebreak = True

    # Simulate p0 having a 256-token system prompt cached in HBM while p1..p7 have 0.
    hbm_hits = {0: 256}
    dram_hits: dict[int, int] = {}
    pool.prefix_hit = lambda req: hbm_hits.get(pool.current, 0)
    pool.host_prefix_hit = lambda p, req, local: dram_hits.get(p, 0)

    # (1) 8 concurrent Turn-1 cold requests MUST ignore the 256-token system prompt
    #     magnet on p0 and spread 1 per partition across p0..p7.
    owners = []
    for i in range(8):
        req = SimpleNamespace(request_id=f"cold-{i}", num_tokens=32768)
        owners.append(pool.assign(req.request_id, req))
    assert sorted(owners) == list(range(8)), f"System prompt magnetized cold Turn-1: {owners}"
    for i in range(8):
        pool.release(f"cold-{i}")

    # (2) Real Turn-2 HBM hit (24000 tokens on p5) routes straight to p5 even if p5
    #     already holds 2 requests (within slack=4).
    pool.requests[5] = 2
    hbm_hits[5] = 24000
    req_hbm = SimpleNamespace(request_id="turn2-hbm", num_tokens=32768)
    assert pool.assign(req_hbm.request_id, req_hbm) == 5
    pool.release(req_hbm.request_id)
    hbm_hits.pop(5)
    pool.requests[5] = 0

    # (3) Real Turn-2 local DRAM hit (32000 tokens on p3 via tier_assign) routes
    #     straight to p3 (pinned local DRAM, zero ReadRemote).
    dram_hits[3] = 32000
    req_dram = SimpleNamespace(request_id="turn2-dram", num_tokens=40960)
    assert pool.assign(req_dram.request_id, req_dram) == 3
    pool.release(req_dram.request_id)

    # (4) Tied real hits on p0 and p1 normalize p0's null block and rotate RR.
    hbm_hits.clear()
    dram_hits.clear()
    dram_hits[0] = 16384
    dram_hits[1] = 16384
    pool._rr_cursor = 0
    r0 = SimpleNamespace(request_id="tie-0", num_tokens=32768)
    r1 = SimpleNamespace(request_id="tie-1", num_tokens=32768)
    p_first = pool.assign(r0.request_id, r0)
    pool.release(r0.request_id)
    p_second = pool.assign(r1.request_id, r1)
    pool.release(r1.request_id)
    assert {p_first, p_second} == {0, 1}, f"Tied hits failed RR rotation: {(p_first, p_second)}"

