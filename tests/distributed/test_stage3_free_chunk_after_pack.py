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
"""pp_stage3_free_chunk_after_pack: each pull chunk of a finished
chunk-staged Stage-3 send frees its own source pages once it is packed (pack
complete on the device) or terminal on every transfer rank, instead of all of
the request's pages waiting for its last chunk's pack.

Worker side: each transfer rank reports a chunk's scheduler page range once
(`TPURaidenConnectorWorker._stage3_free_chunks_check`). Scheduler side: the
pages are freed once every rank reported, keeping their prefix-cache hashes
(`TPURaidenConnectorScheduler._stage3_free_chunk_pages`).
"""

import types
from collections import deque

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request, RequestStatus

from vllm_torchtpu.core.draft_window import DraftWindowGeometry, DraftWindowPool
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    parse_stage3_free_chunk_after_pack,
)
from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
    RaidenSendResults,
)

from .test_stage3_pull_chunks import _cs_stage, _registered, _send, _settle

REPORTER = (7, 0)

# -- worker side --------------------------------------------------------------
# 2500 tokens, 1024-token chunks, 128-token pages: c0 = pages [0, 8),
# c1 = [8, 16), c2 = [16, 20).


def _cf_stage(monkeypatch, window, *, knob=True, **kwargs):
    last, gated, terminals, packed = _cs_stage(monkeypatch, window, **kwargs)
    last._stage3_free_after_pack = True
    last._stage3_free_chunk_after_pack = knob
    last._stage3_chunk_frees = []
    last._stage3_chunk_free_reporter_id = REPORTER
    return last, gated, terminals, packed


def _take(last):
    meta = last.take_pd_send_results()
    return [] if meta is None else [tuple(f[:4]) for f in meta.chunk_frees]


def test_worker_reports_each_packed_chunk_once(monkeypatch):
    """W=1: each chunk is reported once packed; the last chunk is not (the
    base's own report, all chunks packed, frees every page)."""
    last, gated, terminals, packed = _cf_stage(monkeypatch, 1)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    record = last._stage3_chunked_sends["r0"]
    assert record.chunk_pages == ((0, 8), (8, 16), (16, 20))
    meta = last.take_pd_send_results()
    assert meta.chunk_frees == [("r0", 11, 0, 8, REPORTER)]
    assert last.take_pd_send_results() is None  # drained
    done, _ = last.get_finished(set())
    assert "r0" not in done and _take(last) == []
    terminals["done"] = ["r0.c0"]
    last.get_finished(set())  # drains c1
    _settle(last)
    assert _take(last) == [("r0", 11, 8, 16)]
    terminals["done"] = ["r0.c1"]
    last.get_finished(set())
    _settle(last)
    assert _registered(gated) == ["r0.c0", "r0.c1", "r0.c2"]
    done, _ = last.get_finished(set())
    assert done == {"r0"}  # free after pack: all packed
    assert _take(last) == []
    # Terminals of chunks already reported: never a second report.
    terminals["done"] = ["r0.c2"]
    last.get_finished(set())
    assert _take(last) == []


def test_worker_unpacked_chunks_keep_their_pages(monkeypatch):
    """W=8 with one chunk's rows only: c0 is packed and reported; c1, c2
    (still queued, unpacked) are not."""
    last, gated, terminals, packed = _cf_stage(monkeypatch, 8, free_rows=8)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert _registered(gated) == ["r0.c0"]
    assert _take(last) == [("r0", 11, 0, 8)]
    done, _ = last.get_finished(set())
    assert "r0" not in done and _take(last) == []


def test_worker_tail_first_reports_the_tail_pages_first(monkeypatch):
    monkeypatch.setattr(tc, "_stage3_chunk_tail_first", lambda _cfg: True)
    last, gated, terminals, packed = _cf_stage(monkeypatch, 1)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert _take(last) == [("r0", 11, 16, 20)]
    terminals["done"] = ["r0.c2"]
    last.get_finished(set())
    _settle(last)
    assert _take(last) == [("r0", 11, 8, 16)]


def test_worker_published_ahead_reports_after_the_finish(monkeypatch):
    last, gated, terminals, packed = _cf_stage(monkeypatch, 1)
    last.process_send_load(
        TPUConnectorMetadata(reqs_to_send={"r0": _send(2500, ahead=True)})
    )
    tc.TPUConnector.wait_for_save(types.SimpleNamespace(connector_worker=last))
    _settle(last)
    last.get_finished(set())
    assert _take(last) == []  # not scheduler-finished yet
    last.get_finished({"r0"})
    assert _take(last) == [("r0", 11, 0, 8)]


def test_worker_dropped_unpacked_chunks_finish_through_the_base(monkeypatch):
    """Chunks dropped unpacked are terminal: the first folded is reported
    on its own, the last completes the send, whose base report frees the
    rest; c0 is never reported twice."""
    last, gated, terminals, packed = _cf_stage(monkeypatch, 1)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert _take(last) == [("r0", 11, 0, 8)]
    last._stage3_drop_unpacked_chunks("r0")
    # The fold order of the dropped chunks is a set's.
    assert _take(last) in ([("r0", 11, 8, 16)], [("r0", 11, 16, 20)])
    done, _ = last.get_finished(set())
    assert done == {"r0"}


def test_worker_owned_split_never_reports_per_chunk(monkeypatch):
    """A record without chunk pages (owned split: its parts read the source
    blocks until their terminals) reports nothing per chunk."""
    last, gated, terminals, packed = _cf_stage(monkeypatch, 1)
    last._stage3_chunked_sends["s0"] = tc._Stage3ChunkedSend(
        uuid=5,
        local_block_ids=tuple(range(8)),
        num_tokens=1000,
        chunk_ids=("s0.t", "s0.d"),
        terminal={0},
    )
    last._stage3_free_chunks_check("s0")
    assert _take(last) == []


def test_worker_knob_off_reports_nothing(monkeypatch):
    last, gated, terminals, packed = _cf_stage(monkeypatch, 1, knob=False)
    last.process_send_load(TPUConnectorMetadata(reqs_to_send={"r0": _send(2500)}))
    _settle(last)
    assert last._stage3_chunked_sends["r0"].chunk_pages is None
    assert last.take_pd_send_results() is None
    # The knob-gated TPUConnector hook passes through to the base (None).
    conn = object.__new__(tc.TPUConnector)
    conn.connector_worker = last
    assert conn.build_connector_worker_meta() is None


def test_parse_and_aggregate():
    key = "pp_stage3_free_chunk_after_pack"
    base = {"pp_stage3_free_after_pack": True}
    assert parse_stage3_free_chunk_after_pack({}) is False
    assert parse_stage3_free_chunk_after_pack(base) is False
    for value in (True, "true", "1", 1):
        assert parse_stage3_free_chunk_after_pack({**base, key: value}) is True
    with pytest.raises(ValueError, match="requires pp_stage3_free_after_pack"):
        parse_stage3_free_chunk_after_pack({key: True})
    with pytest.raises(ValueError, match=key):
        parse_stage3_free_chunk_after_pack({**base, key: "yes"})
    a = RaidenSendResults(chunk_frees=[("r", 1, 0, 8, (0, 0))])
    b = RaidenSendResults(chunk_frees=[("r", 1, 0, 8, (1, 0))])
    assert a.aggregate(b).chunk_frees == [
        ("r", 1, 0, 8, (0, 0)),
        ("r", 1, 0, 8, (1, 0)),
    ]


# -- scheduler side -------------------------------------------------------------

BLOCK = 16
NUM_BLOCKS = 32
PROMPT = list(range(6 * BLOCK))  # 6 full blocks; a hit covers at most 5
UUID = 11


@pytest.fixture
def kvm():
    init_none_hash(sha256)
    spec = FullAttentionSpec(
        block_size=BLOCK, num_kv_heads=1, head_size=64, dtype=torch.float32
    )
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layer"], spec)],
    )
    return KVCacheManager(
        config,
        max_model_len=1024,
        scheduler_block_size=BLOCK,
        hash_block_size=BLOCK,
        enable_caching=True,
    )


def _request(request_id):
    return Request(
        request_id,
        PROMPT,
        SamplingParams(max_tokens=1),
        None,
        block_hasher=get_request_block_hasher(BLOCK, sha256),
    )


def _admit(kvm, request):
    # Blocks hashed in this "step" count as written (the same-step prefix-hit
    # patch, if the plugin installed it, clears this at each schedule()).
    kvm.block_pool.__dict__.get("_tpu_unwritten_block_ids", set()).clear()
    blocks, hit = kvm.get_computed_blocks(request)[:2]
    assert kvm.allocate_slots(request, request.num_tokens - hit, hit, blocks)
    request.num_computed_tokens = request.num_tokens
    return hit


def _blocks(kvm, req_id):
    return kvm.coordinator.single_type_managers[0].req_to_blocks[req_id]


def _connector(scheduler, *, ranks=2, knob=True, draft_window=None):
    conn = object.__new__(tc.TPURaidenConnectorScheduler)
    conn.block_size = BLOCK
    conn.is_producer = True
    conn._stage3_free_chunk_after_pack = knob
    conn._chunk_free_scheduler = None
    conn._stage3_chunk_free_reports = {}
    conn._chunk_free_stats = {
        "chunks": 0,
        "pages": 0,
        "deferred_pages": 0,
        "skipped_pages": 0,
        "last_log": 0.0,
    }
    conn._stage3_finished_sends = {}
    conn._stage3_send_slot = {}
    conn._stage3_fa_group_index = 0
    conn._stage3_transfer_groups = ()
    conn._draft_window = draft_window
    conn.vllm_config = types.SimpleNamespace(
        parallel_config=types.SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1
        )
    )
    conn.get_finished_count = lambda: ranks
    scheduler.connector = types.SimpleNamespace(connector_scheduler=conn)
    tc.attach_stage3_chunk_free(scheduler)
    return conn


def _scheduler(kvm, **kwargs):
    return types.SimpleNamespace(
        requests={}, kv_cache_manager=kvm, defer_block_free=False, **kwargs
    )


def _finished(kvm, scheduler, conn, req_id="r0"):
    request = _request(req_id)
    _admit(kvm, request)
    request.status = RequestStatus.FINISHED_LENGTH_CAPPED
    scheduler.requests[req_id] = request
    ids = tuple(b.block_id for b in _blocks(kvm, req_id))
    conn._stage3_finished_sends[req_id] = (UUID, ids, len(PROMPT) - 1, {})
    return request, ids


def _out(frees, finished_sending=None):
    return types.SimpleNamespace(
        kv_connector_worker_meta=RaidenSendResults(chunk_frees=list(frees)),
        finished_sending=finished_sending,
    )


def _report(req_id, page0, page1, rank, uuid=UUID):
    return (req_id, uuid, page0, page1, (rank, 0))


def _free_count(kvm):
    return kvm.block_pool.free_block_queue.num_free_blocks


def test_scheduler_frees_a_chunk_only_after_every_rank(kvm):
    scheduler = _scheduler(kvm)
    conn = _connector(scheduler, ranks=2)
    assert conn._chunk_free_scheduler is scheduler
    _, ids = _finished(kvm, scheduler, conn)
    free0 = _free_count(kvm)
    conn.update_connector_output(_out([_report("r0", 0, 2, 0)]))
    assert _free_count(kvm) == free0
    assert all(not b.is_null for b in _blocks(kvm, "r0"))
    # The same rank again does not count twice.
    conn.update_connector_output(_out([_report("r0", 0, 2, 0)]))
    assert _free_count(kvm) == free0
    conn.update_connector_output(_out([_report("r0", 0, 2, 1)]))
    assert _free_count(kvm) == free0 + 2
    blocks = _blocks(kvm, "r0")
    assert blocks[0].is_null and blocks[1].is_null
    assert [b.block_id for b in blocks[2:]] == list(ids[2:])
    pool = kvm.block_pool
    for bid in ids[:2]:
        block = pool.blocks[bid]
        assert block.ref_cnt == 0
        assert block.block_hash is not None  # still in the prefix cache
    # Tail block first in the free queue order (evicted first).
    order = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    assert order.index(ids[1]) < order.index(ids[0])


def test_scheduler_frees_only_reported_chunks(kvm):
    """Only the fully reported chunk is freed; a chunk one rank reported
    and an unreported (unpacked) chunk keep their blocks; reports of
    another uuid, of an unknown request or for a request finishing in the
    same output are dropped; a block the send does not list is skipped."""
    scheduler = _scheduler(kvm)
    conn = _connector(scheduler, ranks=2)
    _, ids = _finished(kvm, scheduler, conn)
    free0 = _free_count(kvm)
    conn.update_connector_output(
        _out(
            [
                _report("r0", 2, 4, 0),
                _report("r0", 2, 4, 1),
                _report("r0", 4, 6, 0),
                _report("r0", 0, 2, 0, uuid=99),
                _report("r0", 0, 2, 1, uuid=99),
                _report("zz", 0, 2, 0),
                _report("zz", 0, 2, 1),
            ]
        )
    )
    assert _free_count(kvm) == free0 + 2
    blocks = _blocks(kvm, "r0")
    assert [b.is_null for b in blocks] == [False, False, True, True, False, False]
    # A mismatching send block list: skipped, never freed.
    conn._stage3_finished_sends["r0"] = (UUID, (0, 0, 0, 0, 0, 0), 95, {})
    conn.update_connector_output(
        _out([_report("r0", 0, 2, 0), _report("r0", 0, 2, 1)])
    )
    assert _free_count(kvm) == free0 + 2
    assert conn._chunk_free_stats["skipped_pages"] == 2
    # Finishing in this output: the send's final free covers it.
    conn._stage3_finished_sends["r0"] = (UUID, ids, 95, {})
    conn.update_connector_output(
        _out([_report("r0", 4, 6, 1)], finished_sending={"r0"})
    )
    assert _free_count(kvm) == free0 + 2
    assert "r0" not in conn._stage3_chunk_free_reports


def test_prefix_hit_on_freed_chunk_pages_and_final_free(kvm):
    """A request with the same prefix admitted after a chunk free hits the
    freed blocks (still hashed) and the blocks r0 still holds; ref counts
    stay exact through r0's final free and never go negative."""
    scheduler = _scheduler(kvm)
    conn = _connector(scheduler, ranks=1)
    r0, ids = _finished(kvm, scheduler, conn)
    conn.update_connector_output(_out([_report("r0", 0, 2, 0)]))
    pool = kvm.block_pool
    assert [pool.blocks[b].ref_cnt for b in ids] == [0, 0, 1, 1, 1, 1]
    r1 = _request("r1")
    assert _admit(kvm, r1) == 5 * BLOCK
    r1_ids = [b.block_id for b in _blocks(kvm, "r1")]
    assert r1_ids[:5] == list(ids[:5])
    assert [pool.blocks[b].ref_cnt for b in ids] == [1, 1, 2, 2, 2, 1]
    # r0's final free (finished_sending) after the partial free.
    conn.update_connector_output(_out([], finished_sending={"r0"}))
    kvm.free(r0)
    assert [pool.blocks[b].ref_cnt for b in ids] == [1, 1, 1, 1, 1, 0]
    kvm.free(r1)
    assert all(pool.blocks[b].ref_cnt == 0 for b in set(ids) | set(r1_ids))
    assert _free_count(kvm) == NUM_BLOCKS - 1  # all but the null block
    queued = {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}
    assert len(queued) == NUM_BLOCKS - 1


def test_final_free_after_partial_frees_no_double_free(kvm):
    scheduler = _scheduler(kvm)
    conn = _connector(scheduler, ranks=1)
    r0, ids = _finished(kvm, scheduler, conn)
    conn.update_connector_output(
        _out([_report("r0", 0, 2, 0), _report("r0", 4, 6, 0)])
    )
    # A replayed report after the free: no second free.
    conn._stage3_chunk_free_reports.clear()
    conn.update_connector_output(_out([_report("r0", 0, 2, 0)]))
    assert conn._stage3_free_chunk_pages("r0", [(0, 2)]) == 0
    pool = kvm.block_pool
    assert [pool.blocks[b].ref_cnt for b in ids] == [0, 0, 1, 1, 0, 0]
    conn.update_connector_output(_out([], finished_sending={"r0"}))
    kvm.free(r0)
    assert all(pool.blocks[b].ref_cnt == 0 for b in ids)
    assert _free_count(kvm) == NUM_BLOCKS - 1
    # A late report after the send finished is ignored.
    conn.update_connector_output(_out([_report("r0", 2, 4, 0)]))
    assert _free_count(kvm) == NUM_BLOCKS - 1
    assert not conn._stage3_chunk_free_reports


def test_scheduler_knob_off_no_change(kvm):
    scheduler = _scheduler(kvm)
    conn = _connector(scheduler, ranks=1, knob=False)
    assert conn._chunk_free_scheduler is None
    _, ids = _finished(kvm, scheduler, conn)
    free0 = _free_count(kvm)
    conn.update_connector_output(_out([_report("r0", 0, 2, 0)]))
    assert _free_count(kvm) == free0
    assert all(not b.is_null for b in _blocks(kvm, "r0"))


def test_frees_go_through_the_pool_hooks_and_defer_behind_inflight_steps(kvm):
    """Host write-back watches frees through the block pool's (instance)
    free_blocks hook and flushes a pending store before a reused block is
    overwritten; chunk frees go through that hook. A free while a step that
    may touch the request is in flight is deferred, as vLLM's own frees."""
    pool = kvm.block_pool
    seen = []
    orig = pool.free_blocks

    def free_blocks(blocks):
        blocks = list(blocks)
        seen.append([b.block_id for b in blocks])
        orig(blocks)

    pool.free_blocks = free_blocks
    scheduler = _scheduler(kvm)
    scheduler.defer_block_free = True
    scheduler.deferred_frees = deque()
    scheduler.sched_step_seq = 7
    in_flight = {"v": True}
    scheduler._request_blocks_can_be_freed = lambda request: not in_flight["v"]
    conn = _connector(scheduler, ranks=1)
    _, ids = _finished(kvm, scheduler, conn)
    free0 = _free_count(kvm)
    conn.update_connector_output(_out([_report("r0", 0, 2, 0)]))
    assert _free_count(kvm) == free0 and not seen
    assert [(s, [b.block_id for b in bl]) for s, bl in scheduler.deferred_frees] == [
        (7, list(ids[:2]))
    ]
    in_flight["v"] = False
    conn.update_connector_output(_out([_report("r0", 2, 4, 0)]))
    assert seen == [[ids[3], ids[2]]]
    assert _free_count(kvm) == free0 + 2


def test_draft_window_slots_unpinned_so_reuse_invalidates_inflight_store(kvm):
    """pp_draft_kv_window: a freed chunk's draft slots are unpinned (stay
    mapped, LRU). A block reused outside the new request's window then
    clears its slot and marks an in-flight host store of the old content
    invalid, instead of keeping a stale slot the new owner overwrites."""
    geom = DraftWindowGeometry(
        window_tokens=2 * BLOCK,
        block_tokens=BLOCK,
        align_tokens=BLOCK,
        max_live=4,
        finished=4,
    )
    window = DraftWindowPool(geom)
    scheduler = _scheduler(kvm)
    conn = _connector(scheduler, ranks=1, draft_window=window)
    _, ids = _finished(kvm, scheduler, conn)
    window.reserve("r0", window.window_need(len(PROMPT), 0))
    window.note_allocation("r0", len(PROMPT), list(ids), 0)
    tail = ids[5]
    assert window.is_valid(tail)
    window.note_store("job", [(tail, "h5")])
    assert window.host_has_draft("h5")
    conn.update_connector_output(_out([_report("r0", 4, 6, 0)]))
    assert _blocks(kvm, "r0")[5].is_null
    assert window.is_valid(tail) and tail in window._lru  # unpinned, mapped
    # The block is handed to another request outside its window.
    window.reserve("r1", 0)
    window.note_allocation("r1", 20 * BLOCK, [tail] + [100 + i for i in range(19)], 0)
    assert not window.is_valid(tail)
    assert not window.host_has_draft("h5")


def test_worker_init_validation(monkeypatch):
    from .raiden_test_utils import minimax_m3_vllm_config
    from .test_stage3_pull_chunks import (
        CHUNK,
        _packed_env,
        _pp8_stage_caches,
        _stage_pools,
    )

    full, stages = _pp8_stage_caches()
    _packed_env(monkeypatch, 7, [_stage_pools(c) for c in stages])
    monkeypatch.setattr(f"{tc.__name__}.get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(
        f"{tc.__name__}.get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(tc, "_stage3_register_async", lambda _c: True)
    monkeypatch.setattr(tc, "_stage3_chunk_staging", lambda _c: 8)

    def worker(chunk_tokens, **extra):
        monkeypatch.setattr(tc, "_stage3_pull_chunk_tokens", lambda _c: chunk_tokens)
        cfg = minimax_m3_vllm_config(
            is_producer=True, dcp_size=8, tp_size=1, packed_staging_rows=512
        )
        cfg.parallel_config.pipeline_parallel_size = 8
        cfg.kv_transfer_config.kv_connector_extra_config.update(extra)
        return tc.TPURaidenConnectorWorker(cfg)

    on = {"pp_stage3_free_after_pack": True, "pp_stage3_free_chunk_after_pack": True}
    assert worker(CHUNK, **on)._stage3_free_chunk_after_pack is True
    assert (
        worker(CHUNK, pp_stage3_free_after_pack=True)._stage3_free_chunk_after_pack
        is False
    )
    with pytest.raises(ValueError, match="requires pp_stage3_free_after_pack"):
        worker(CHUNK, pp_stage3_free_chunk_after_pack=True)
    with pytest.raises(ValueError, match="multiple of the block size"):
        worker(CHUNK + 64, **on)


def test_attach_walks_multi_connector_children(kvm):
    scheduler = _scheduler(kvm)
    conn = _connector(scheduler, ranks=1)
    conn._chunk_free_scheduler = None
    other = types.SimpleNamespace(connector_scheduler=None)
    scheduler.connector = types.SimpleNamespace(
        _connectors=[other, types.SimpleNamespace(connector_scheduler=conn)]
    )
    tc.attach_stage3_chunk_free(scheduler)
    assert conn._chunk_free_scheduler is scheduler
    # Context parallelism: a scheduler block is not one Stage-3 page.
    conn.vllm_config.parallel_config.prefill_context_parallel_size = 2
    with pytest.raises(ValueError, match="no context parallelism"):
        conn.attach_chunk_free_scheduler(scheduler)
