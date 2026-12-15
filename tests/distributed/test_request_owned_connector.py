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
"""Request-owned Raiden Stage-3 for MiniMax M3 (default off): a TP 8 / DCP 8
producer ships each request whole to its owner on a DCP 1 decode with
kv_rank_partitions (decode_dp_attention). Owner math, producer spans,
admission topology, layout fingerprint, scheduler metadata check, and the
decode's owner-only submit with non-owner completion."""

import types

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import layout_fingerprint as rlf
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_request_owned_spans,
    request_owned_destination,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
    TAG_MM3_IDX,
    TAG_MM3_KV,
    TAG_MM3_SCALE,
)

from .raiden_test_utils import minimax_m3_named_kv_caches, minimax_m3_vllm_config

PAGE, DCP, PARTS = 128, 8, 8


@pytest.fixture
def mm3_env(monkeypatch):
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
    monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)
    return monkeypatch


def _producer_config(**extra):
    cfg = minimax_m3_vllm_config(is_producer=True, dcp_size=1, tp_size=8)
    cfg.parallel_config.decode_context_parallel_size = DCP
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        {"destination_kv_rank_partitions": PARTS, **extra}
    )
    return cfg


def _consumer_config(parts=PARTS, dcp=1):
    cfg = minimax_m3_vllm_config(is_producer=False, dcp_size=dcp, tp_size=8)
    cfg.additional_config = {"kv_rank_partitions": parts}
    return cfg


# ---------------------------------------------------------------------------
# Owner math and the producer -> owner page map
# ---------------------------------------------------------------------------


def test_owner_and_local_ids():
    ppr = 100
    assert request_owned_destination([300, 301, 399], ppr) == (3, [0, 1, 99])
    assert request_owned_destination([7], ppr) == (0, [7])
    with pytest.raises(ValueError, match="span several"):
        request_owned_destination([300, 400], ppr)
    with pytest.raises(ValueError):
        request_owned_destination([], ppr)
    with pytest.raises(ValueError):
        request_owned_destination([1], 0)


@pytest.mark.parametrize("num_tokens", [1, 129, 8 * 128, 8 * 128 * 5 + 77])
def test_every_page_lands_once_at_the_owners_local_page(num_tokens):
    """Producer rank r's page j (request page c = 8j + r) lands at byte
    c * live of the owner's request space, i.e. on the owner's local page
    bt_loc[c] (dst_device_block_ids = local ids, one per 128-token page)."""
    live, ppr, owner = 4096, 200, 5
    pages = -(-num_tokens // PAGE)
    engine_blocks = [owner * ppr + 3 + 2 * c for c in range(pages)]
    got_owner, bt_loc = request_owned_destination(engine_blocks, ppr)
    assert got_owner == owner
    landed = {}
    src_blocks = list(range(900, 900 + -(-num_tokens // (PAGE * DCP))))
    for rank in range(DCP):
        reg = lower_request_owned_spans(
            tag=TAG_MM3_KV, num_tokens=num_tokens, page_tokens=PAGE,
            dcp_size=DCP, transfer_rank=rank, owner_unit=0,
            live_bytes_per_block=live, block_ids=src_blocks,
        )  # fmt: skip
        for span in reg.spans:
            assert span.dst_unit_ordinal == 0 and span.size_bytes == live
            c, rem = divmod(span.dst_offset_bytes, live)
            assert rem == 0 and c not in landed
            landed[c] = (rank, reg.block_ids[span.src_block_ordinal])
    assert sorted(landed) == list(range(pages))
    for c, (rank, src_block) in landed.items():
        assert rank == c % DCP and src_block == src_blocks[c // DCP]
        assert 0 <= bt_loc[c] < ppr


# ---------------------------------------------------------------------------
# Admission topology and pools
# ---------------------------------------------------------------------------


def _topology(cfg, producer):
    worker = types.SimpleNamespace(vllm_config=cfg, tp_size=8, is_producer=producer)
    worker._raiden_minimax_request_owned_topology = types.MethodType(
        tc.TPURaidenConnectorWorker._raiden_minimax_request_owned_topology, worker
    )
    return tc.TPURaidenConnectorWorker._raiden_minimax_admission_topology(worker)


def test_default_off(mm3_env):
    cfg = minimax_m3_vllm_config(is_producer=True, dcp_size=8, tp_size=8)
    assert tc._stage3_request_owned(cfg) == 0
    assert _topology(cfg, True) == "tp8dp1dcp8_prefill"
    assert tc._stage3_request_owned(minimax_m3_vllm_config(is_producer=False)) == 0
    # Outside MiniMax admission the keys are inert.
    mm3_env.delenv("TPU_RAIDEN_MINIMAX_ADMISSION")
    assert tc._stage3_request_owned(_producer_config()) == 0
    assert tc._stage3_request_owned(_consumer_config()) == 0


def test_producer_topology(mm3_env):
    assert _topology(_producer_config(), True) == "tp8dp1dcp8_prefill_kvrp8"
    # The symmetric check (dst DCP == producer DCP) would refuse dst DCP 1.
    with pytest.raises(ValueError, match="destination_decode_context_parallel"):
        _topology(_producer_config(destination_decode_context_parallel_size=8), True)
    with pytest.raises(ValueError, match="TPU_RAIDEN_DST_SHARDS=4.*dst_shards=8"):
        _topology(_producer_config(destination_kv_rank_partitions=4), True)
    cfg = _producer_config()
    cfg.parallel_config.cp_kv_cache_interleave_size = 64
    with pytest.raises(ValueError, match="cp_kv_cache_interleave_size=128"):
        _topology(cfg, True)
    cfg = _producer_config()
    cfg.parallel_config.decode_context_parallel_size = 1
    with pytest.raises(ValueError, match="tensor_parallel_size =="):
        _topology(cfg, True)
    with pytest.raises(ValueError, match="packed staging"):
        _topology(_producer_config(packed_staging_rows=64), True)
    cfg = _producer_config()
    cfg.parallel_config.pipeline_parallel_size = 8
    with pytest.raises(ValueError, match="PP=1"):
        _topology(cfg, True)
    with pytest.raises(ValueError, match=">= 0"):
        tc._raiden_dst_kv_rank_partitions(
            _producer_config(destination_kv_rank_partitions="x")
        )


def test_consumer_topology(mm3_env):
    assert _topology(_consumer_config(), False) == "tp8dp1dcp1_decode_kvrp8"
    with pytest.raises(ValueError, match="decode_context_parallel_size=1"):
        _topology(_consumer_config(dcp=8), False)
    with pytest.raises(ValueError, match="tensor_parallel_size=4"):
        _topology(_consumer_config(parts=4), False)


def _manifest(num_blocks=8, num_draft_layers=0):
    return rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=minimax_m3_named_kv_caches(
            num_blocks=num_blocks, num_draft_layers=num_draft_layers,
            dcp_kv_heads=4, shared_scales=1,
        ),
        raw_tensors=(),
        block_size_tokens=PAGE,
    )  # fmt: skip


def _with_draft(cfg, heads=4):
    cfg.speculative_config = types.SimpleNamespace(
        draft_model_config=types.SimpleNamespace(get_total_num_kv_heads=lambda: heads)
    )
    return cfg


def _draft_manifest(draft_page_shape, num_blocks=8, draft_blocks=None):
    import torch

    caches = minimax_m3_named_kv_caches(
        num_blocks=num_blocks, num_draft_layers=0, dcp_kv_heads=4, shared_scales=1
    )
    caches["model.layers.4.self_attn.attn"] = torch.zeros(
        (draft_blocks or num_blocks, *draft_page_shape), dtype=torch.float8_e4m3fn
    )
    return rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches, raw_tensors=(), block_size_tokens=PAGE
    )


# Producer DCP 8, 2 ranks per head: a page holds 4 blocks of one head
# (512 token-heads, 128 KiB); decode split 4: a page holds 2 sub-blocks of
# 32 tokens (64 token-heads, 16 KiB), every engine block id.
P_DRAFT, D_DRAFT = (128, 2, 4, 128), (32, 1, 4, 128)


def test_pools_and_draft_geometry(mm3_env):
    assert tc._check_request_owned_pools(_manifest(24), _consumer_config()) == 24
    assert tc._check_request_owned_pools(_manifest(24), _producer_config()) == 0
    assert tc._request_owned_draft_geometry(_manifest(), _consumer_config()) is None
    d = tc._request_owned_draft_geometry(
        _draft_manifest(D_DRAFT, 3), _with_draft(_consumer_config())
    )
    p = tc._request_owned_draft_geometry(
        _draft_manifest(P_DRAFT), _with_draft(_producer_config())
    )
    assert (p.head_ranks, p.split, p.page_token_heads) == (2, 4, 512)
    assert (d.head_ranks, d.page_token_heads) == (2, 64)
    with pytest.raises(ValueError, match="draft model"):
        tc._request_owned_draft_geometry(_draft_manifest(D_DRAFT), _consumer_config())
    with pytest.raises(ValueError, match="must divide"):
        tc._request_owned_draft_geometry(
            _draft_manifest(D_DRAFT), _with_draft(_consumer_config(), heads=3)
        )


def test_draft_chunks_reach_the_decode_layout():
    """P rank 2h+j, block b (b % 2 == j) at slot (b % 8) // 2 of page b // 8;
    D sub-block k (32 tokens) of head h on rank 2h + k % 2, slot k // 2 of
    engine page b. Every (b, h, k) lands exactly once."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        lower_request_owned_draft_spans,
    )

    chunk, heads, hr, split = 8192, 4, 2, 4
    p_live, d_page = 4 * split * chunk, 2 * chunk
    num_tokens = 8 * PAGE * 2 + 3 * PAGE + 5  # 20 pages, 3 scheduler blocks
    pages = 20
    seen = {}
    for rank in range(DCP):
        h, j = divmod(rank, hr)
        reg = lower_request_owned_draft_spans(
            tag="mm3.draft", num_tokens=num_tokens, page_tokens=PAGE,
            src_dcp_size=DCP, transfer_rank=rank, head_ranks=hr, split=split,
            live_bytes_per_block=p_live, block_ids=[40, 41, 42], unit_base=1,
        )  # fmt: skip
        assert reg.dst_space_version == 1
        for sp in reg.spans:
            assert sp.size_bytes == chunk
            slot, rem = divmod(sp.src_offset_bytes, split * chunk)
            k = rem // chunk
            b = sp.src_block_ordinal * DCP + slot * hr + j
            assert b % hr == j and b < pages
            unit = sp.dst_unit_ordinal - 1
            assert unit == hr * h + k % hr
            assert sp.dst_offset_bytes == b * d_page + (k // hr) * chunk
            assert (b, h, k) not in seen
            seen[(b, h, k)] = unit
    assert len(seen) == pages * heads * split
    # Each decode rank gets 2 sub-blocks of each block: its whole page.
    per_unit = {}
    for unit in seen.values():
        per_unit[unit] = per_unit.get(unit, 0) + 1
    assert per_unit == {u: pages * 2 for u in range(8)}
    with pytest.raises(ValueError, match="multiple of head_ranks"):
        lower_request_owned_draft_spans(
            tag="t", num_tokens=num_tokens, page_tokens=PAGE, src_dcp_size=DCP,
            transfer_rank=0, head_ranks=hr, split=3, live_bytes_per_block=p_live,
            block_ids=[40, 41, 42], unit_base=1,
        )  # fmt: skip


# ---------------------------------------------------------------------------
# Layout fingerprint
# ---------------------------------------------------------------------------


def _layout(tensor):
    shape = tuple(tensor.shape)
    order = tuple(range(len(shape) - 1, -1, -1))
    if len(shape) == 3:
        return (order, ((8, 128),), 32)
    p = shape[-2]
    return (order, ((p, 128), (p, 1)), 8 * tensor.element_size())


def _fp(manifest, *, tp, dcp, **kw):
    return rlf.measured_minimax_m3_layout_fingerprint(
        manifest, page_tokens=PAGE, tp_size=tp, dcp_size=dcp, interleave_size=128,
        layout_getter=_layout,
        package_version=lambda name: {"torch_tpu": "2.9", "libtpu": "0.1"}[name],
        **kw,
    )  # fmt: skip


def test_fingerprint_pairs_dcp_producer_with_request_owned_decode():
    # Same page layout (every KV head per page), different block counts.
    prefill, decode = _manifest(8), _manifest(3)
    fp_p, payload = _fp(prefill, tp=8, dcp=8, request_owned=True)
    fp_d, _ = _fp(decode, tp=8, dcp=1, request_owned=True)
    assert fp_p == fp_d
    assert payload["request_owned"] is True and "dcp_size" not in payload
    # Without the mode the geometry differs; one side in it never pairs.
    assert _fp(prefill, tp=8, dcp=8)[0] != _fp(decode, tp=8, dcp=1)[0]
    assert _fp(decode, tp=8, dcp=1)[0] != fp_d
    # A different per-page layout still refuses.
    other = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=minimax_m3_named_kv_caches(
            num_draft_layers=0, dcp_kv_heads=2, shared_scales=1
        ),
        raw_tensors=(),
        block_size_tokens=PAGE,
    )
    assert _fp(other, tp=8, dcp=1, request_owned=True)[0] != fp_p


def test_fingerprint_pairs_draft_by_token_head_bytes():
    fp_p, payload = _fp(
        _draft_manifest(P_DRAFT), tp=8, dcp=8, request_owned=True,
        draft_page_token_heads=512,
    )  # fmt: skip
    fp_d, _ = _fp(
        _draft_manifest(D_DRAFT, 3), tp=8, dcp=1, request_owned=True,
        draft_page_token_heads=64,
    )  # fmt: skip
    assert fp_p == fp_d
    assert payload["layouts"]["mm3.draft"]["token_head_bytes"] == 256
    # A plain-TP decode draft (1 padded head per rank, 128 tokens) refuses.
    fp_tp, _ = _fp(
        _draft_manifest((128, 1, 4, 128), 3), tp=8, dcp=1, request_owned=True,
        draft_page_token_heads=64,
    )  # fmt: skip
    assert fp_tp != fp_p
    with pytest.raises(ValueError, match="token-heads"):
        _fp(_draft_manifest(P_DRAFT), tp=8, dcp=8, request_owned=True)


# ---------------------------------------------------------------------------
# Scheduler metadata
# ---------------------------------------------------------------------------


def _load_params(**kw):
    params = {
        "req_id": "src-1",
        "uuid": 12345,
        "num_tokens": 1023,
        "src_controller_address": "10.0.0.1:47700",
        "src_job_name": "prefill",
        "src_engine_id": "prefill-engine",
        "src_data_replica_idx": 0,
        "src_parallelism": 8,
        "dst_tp_size": 8,
        "dst_dcp_size": 1,
    }
    params.update(kw)
    return params


def test_scheduler_requires_matching_partitions(mm3_env):
    sched = tc.TPURaidenConnectorScheduler(_consumer_config())
    req = types.SimpleNamespace(request_id="dst-1", num_prompt_tokens=1024)
    assert sched._validate_load_params(req, _load_params(dst_kv_rank_partitions=8)) is None
    err = sched._validate_load_params(req, _load_params(req_id="src-2"))
    assert err is not None and "kv_rank_partitions" in err
    plain = tc.TPURaidenConnectorScheduler(
        minimax_m3_vllm_config(is_producer=False, dcp_size=1)
    )
    err = plain._validate_load_params(
        req, _load_params(req_id="src-3", dst_kv_rank_partitions=8)
    )
    assert err is not None and "kv_rank_partitions" in err


# ---------------------------------------------------------------------------
# Producer registration
# ---------------------------------------------------------------------------


class _Facade:
    def __init__(self):
        self.calls = []

    def register_request_blocks(self, **kwargs):
        self.calls.append(kwargs)


GEOMETRY = {TAG_MM3_KV: (65536, 65536), TAG_MM3_IDX: (8704, 8704), TAG_MM3_SCALE: (4096, 4096)}


@pytest.mark.parametrize("rank", [0, 3, 7])
def test_producer_registers_request_owned_spans(mm3_env, rank):
    worker = tc.TPURaidenConnectorWorker(_producer_config())
    worker._stage3_row_geometry = dict(GEOMETRY)
    facade = _Facade()
    mm3_env.setattr(worker, "_require_stage3_controller", lambda: (facade, "x:1"))
    mm3_env.setattr(worker, "_local_raiden_transfer_rank", lambda: rank)
    mm3_env.setattr(worker, "_raiden_transfer_parallelism", lambda: 8)
    worker._raiden_work_unit = types.SimpleNamespace(rank=rank)
    meta = tc.TPUConnectorMetadata()
    num_tokens = 2 * PAGE * DCP + 3 * PAGE + 1  # 20 pages, 3 scheduler blocks
    meta.reqs_to_send["r"] = types.SimpleNamespace(
        uuid=7, local_block_ids=[40, 41, 42], num_tokens=num_tokens,
        expiration_time=1e20,
    )  # fmt: skip
    worker._register_stage3_request_row_spans(meta)
    (call,) = facade.calls
    assert call["block_ids"] == [40, 41, 42]
    assert [reg.tag for reg in call["pool_spans"]] == list(GEOMETRY)
    for reg in call["pool_spans"]:
        live = GEOMETRY[reg.tag][0]
        pages = [j * DCP + rank for j in range(3) if j * DCP + rank < 20]
        assert [
            (s.src_block_ordinal, s.dst_offset_bytes, s.size_bytes, s.dst_unit_ordinal)
            for s in reg.spans
        ] == [(c // DCP, c * live, live, 0) for c in pages]


# ---------------------------------------------------------------------------
# Decode submit: owner-only destination unit, local ids, non-owner completion
# ---------------------------------------------------------------------------


def _consumer_worker(mm3_env, tp_rank):
    worker = tc.TPURaidenConnectorWorker(_consumer_config())
    worker.tp_rank = tp_rank
    worker.tp_size = 8
    worker._stage3_owned_pages_per_rank = 100
    worker._raiden_work_unit = "unit"
    mm3_env.setattr(worker, "_require_stage3_controller", lambda: (None, "d:1"))
    mm3_env.setattr(worker, "_stage3_tp_group", lambda: None)
    mm3_env.setattr(
        worker, "_raiden_destination_work_units", lambda: [f"u{i}" for i in range(8)]
    )
    return worker


def _load_meta(blocks):
    return tc._Stage3LoadMeta(
        uuid=11, source_req_id="src", local_block_ids=blocks, num_tokens=3 * PAGE,
        src_controller_address="p:1", src_job_name="prefill",
        src_engine_id="prefill-engine", src_data_replica_idx=0, src_parallelism=8,
    )  # fmt: skip


@pytest.mark.parametrize("tp_rank", [0, 3])
def test_decode_submits_to_owner_at_local_ids(mm3_env, tp_rank):
    worker = _consumer_worker(mm3_env, tp_rank)
    captured = {}

    def _leader(**kwargs):
        captured.update(kwargs)
        return ("accepted", 1.0, "", 0, 0)

    mm3_env.setattr(worker, "_submit_stage3_load_as_leader", _leader)
    meta = tc.TPUConnectorMetadata()
    meta.reqs_to_load["dst"] = _load_meta([305, 300, 377])
    worker._submit_stage3_loads(meta, engine=None, synchronous=True)
    assert captured["dst_units"] == ["u3"]
    assert captured["local_blocks"] == [5, 0, 77]
    # The scheduler-visible ids (failures, cleanup) stay engine ids.
    assert worker._load_block_ids["dst"] == [305, 300, 377]
    assert "dst" in worker._stage3_controller_accepted
    if tp_rank == 3:
        assert not worker._stage3_nonowner_loads
        assert worker._stage3_nonowner_terminals() == []
    else:
        assert worker._stage3_nonowner_loads == {"dst"}
        assert worker._stage3_nonowner_terminals() == ["dst"]
        assert not worker._stage3_nonowner_loads


def test_decode_nonowner_waits_for_submission_and_skips_failures(mm3_env):
    worker = _consumer_worker(mm3_env, 0)
    worker._stage3_nonowner_loads = {"inflight", "failed", "accepted"}
    worker._stage3_inflight_submits = {"inflight"}
    worker._stage3_controller_accepted = {"inflight", "accepted"}
    worker._stage3_terminal_loads = {"failed"}
    assert worker._stage3_nonowner_terminals() == ["accepted"]
    assert worker._stage3_nonowner_loads == {"inflight"}


def test_decode_rejects_blocks_across_partitions(mm3_env):
    worker = _consumer_worker(mm3_env, 0)
    released = []
    mm3_env.setattr(
        worker,
        "_stage3_release_producer_registration",
        lambda req_id, meta, synchronous=False: released.append(req_id),
    )
    mm3_env.setattr(
        worker,
        "_submit_stage3_load_as_leader",
        lambda **_: pytest.fail("must not submit"),
    )
    meta = tc.TPUConnectorMetadata()
    meta.reqs_to_load["dst"] = _load_meta([305, 401, 377])
    worker._submit_stage3_loads(meta, engine=None, synchronous=True)
    assert "dst" in worker._failed_recving
    assert worker._failed_block_ids >= {305, 401, 377}
    assert released == ["dst"]


def test_decode_draft_submit_lists_owner_then_every_unit(mm3_env):
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import TAG_MM3_DRAFT

    worker = _consumer_worker(mm3_env, 0)
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 64)
    worker._stage3_row_geometry = {**GEOMETRY, TAG_MM3_DRAFT: (16384, 16384)}
    worker._stage3_state_group_count = 0
    captured = {}

    def _start(_facade, **kwargs):
        captured.update(kwargs)
        return True

    mm3_env.setattr(worker, "_start_stage3_transfer_with_d5_retry", _start)
    mm3_env.setattr(worker, "_stage3_source_work_units", lambda _m: ["s"] * 8)
    mm3_env.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
    worker._stage3_source_facades["p:1"] = object()
    meta = tc.TPUConnectorMetadata()
    meta.reqs_to_load["dst"] = _load_meta([305, 300, 377])
    worker._submit_stage3_loads(meta, engine=None, synchronous=True)
    assert captured["dst_units"] == ["u3", *(f"u{i}" for i in range(8))]
    assert captured["transfer_pool_tags"] == [*GEOMETRY, TAG_MM3_DRAFT]
    assert captured["dst_device_block_ids"] == [5, 0, 77] * 3 + [305, 300, 377]
    assert captured["dst_block_counts"] == [3, 3, 3, 3]
    # Every rank is a draft destination: it waits for its native terminal.
    assert not worker._stage3_nonowner_loads


def test_producer_registers_draft_spans(mm3_env):
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import TAG_MM3_DRAFT

    worker = tc.TPURaidenConnectorWorker(_producer_config())
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 512)
    worker._stage3_row_geometry = {**GEOMETRY, TAG_MM3_DRAFT: (131072, 131072)}
    facade = _Facade()
    mm3_env.setattr(worker, "_require_stage3_controller", lambda: (facade, "x:1"))
    mm3_env.setattr(worker, "_local_raiden_transfer_rank", lambda: 5)
    mm3_env.setattr(worker, "_raiden_transfer_parallelism", lambda: 8)
    worker._raiden_work_unit = types.SimpleNamespace(rank=5)
    meta = tc.TPUConnectorMetadata()
    meta.reqs_to_send["r"] = types.SimpleNamespace(
        uuid=7, local_block_ids=[40], num_tokens=8 * PAGE, expiration_time=1e20
    )
    worker._register_stage3_request_row_spans(meta)
    (call,) = facade.calls
    draft = call["pool_spans"][-1]
    assert draft.tag == TAG_MM3_DRAFT
    # Rank 5 = head 2, parity 1: blocks 1, 3, 5, 7 to units 4, 5 (+1).
    assert {s.dst_unit_ordinal for s in draft.spans} == {5, 6}
    assert len(draft.spans) == 4 * 4
    assert all(s.dst_unit_ordinal == 0 for s in call["pool_spans"][0].spans)
