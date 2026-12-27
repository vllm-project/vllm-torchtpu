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

import dataclasses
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


def _topology(cfg, producer, tp_size=8):
    worker = types.SimpleNamespace(
        vllm_config=cfg, tp_size=tp_size, is_producer=producer
    )
    for name in (
        "_raiden_minimax_request_owned_topology",
        "_raiden_minimax_request_owned_pipeline_topology",
    ):
        setattr(
            worker,
            name,
            types.MethodType(getattr(tc.TPURaidenConnectorWorker, name), worker),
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
    # A pipeline producer must be PP x TP 1 (`test_pipeline_producer_topology`).
    cfg = _producer_config()
    cfg.parallel_config.pipeline_parallel_size = 8
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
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
    cfg = _consumer_config()
    cfg.parallel_config.pipeline_parallel_size = 2
    with pytest.raises(ValueError, match="consumer requires PP=1"):
        _topology(cfg, False)


# ---------------------------------------------------------------------------
# Pipeline (PP x TP 1) producer for a request-owned decode
# ---------------------------------------------------------------------------


def _pp_producer_config(pp=8, **extra):
    cfg = minimax_m3_vllm_config(is_producer=True, dcp_size=1, tp_size=1)
    cfg.parallel_config.pipeline_parallel_size = pp
    cfg.parallel_config.decode_context_parallel_size = 1
    cfg.kv_transfer_config.kv_connector_extra_config.update(
        {"destination_kv_rank_partitions": PARTS, **extra}
    )
    return cfg


def test_pipeline_producer_topology(mm3_env):
    mm3_env.setenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", "1")
    assert _topology(_pp_producer_config(), True, tp_size=1) == "pp8_prefill_kvrp8"
    assert _topology(_pp_producer_config(pp=4), True, tp_size=1) == "pp4_prefill_kvrp8"
    with pytest.raises(ValueError, match="packed staging"):
        _topology(_pp_producer_config(packed_staging_rows=64), True, tp_size=1)
    with pytest.raises(ValueError, match="TPU_RAIDEN_DST_SHARDS=4"):
        _topology(
            _pp_producer_config(destination_kv_rank_partitions=4), True, tp_size=1
        )
    with pytest.raises(ValueError, match="destination_decode_context_parallel"):
        _topology(
            _pp_producer_config(destination_decode_context_parallel_size=8),
            True,
            tp_size=1,
        )
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        _topology(_pp_producer_config(), True, tp_size=8)
    with pytest.raises(ValueError, match="pipeline_parallel_size in"):
        _topology(_pp_producer_config(pp=3), True, tp_size=1)
    mm3_env.delenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER")
    with pytest.raises(ValueError, match="TPU_RAIDEN_POOL_TAGS_PER_LAYER=1"):
        _topology(_pp_producer_config(), True, tp_size=1)
    # Without the key the pipeline producer keeps its DCP-destination check.
    cfg = _pp_producer_config()
    cfg.kv_transfer_config.kv_connector_extra_config.pop(
        "destination_kv_rank_partitions"
    )
    assert tc._stage3_request_owned(cfg) == 0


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


def _draft_submit(
    mm3_env,
    *,
    slabs: bool,
    loads=None,
    flat: bool = False,
    single: bool = False,
    landing: int = 0,
):
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owner_draft_tag,
    )

    worker = _consumer_worker(mm3_env, 0)
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 64)
    draft_tags = (
        [owner_draft_tag(TAG_MM3_DRAFT, o) for o in range(8)] if slabs else [TAG_MM3_DRAFT]
    )
    worker._stage3_row_geometry = {**GEOMETRY, **{t: (16384, 16384) for t in draft_tags}}
    worker._stage3_owned_slabs = 8 if slabs else 0
    worker._stage3_owned_slab_flat = flat
    worker._stage3_state_group_count = 0
    mm3_env.setattr(tc, "_stage3_draft_single_tag", lambda _cfg: single)
    if landing:
        worker._stage3_draft_landing = {"draft.0": object()}
        worker._stage3_draft_landing_free = list(range(landing))
        worker._stage3_draft_landing_rows = {}
        worker._stage3_draft_landing_retired = {}
    captured = []

    def _start(_facade, **kwargs):
        captured.append(kwargs)
        return True

    mm3_env.setattr(worker, "_start_stage3_transfer_with_d5_retry", _start)
    mm3_env.setattr(worker, "_stage3_source_work_units", lambda _m: ["s"] * 8)
    mm3_env.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
    worker._stage3_source_facades["p:1"] = object()
    meta = tc.TPUConnectorMetadata()
    for dst, load in (loads or {"dst": _load_meta([305, 300, 377])}).items():
        meta.reqs_to_load[dst] = load
    worker._submit_stage3_loads(meta, engine=None, synchronous=True)
    return worker, captured


def test_decode_draft_submit_rotates_units_owner_first(mm3_env):
    """Draft slabs: every unit once (the native controller refuses
    duplicates), rotated so the owner (3) is ordinal 0; the owner's draft
    slab tag at the owner-local ids."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owner_draft_tag,
    )

    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        owned_part_req_id,
        owned_part_uuid,
    )

    worker, captured = _draft_submit(mm3_env, slabs=True)
    # Two transfers: the controller wants every tag of one transfer on
    # every destination unit with uniform extents.
    target, draft = captured
    assert target["dst_units"] == ["u3"]
    assert target["transfer_pool_tags"] == list(GEOMETRY)
    assert target["dst_device_block_ids"] == [5, 0, 77] * 3
    assert target["dst_block_counts"] == [3, 3, 3]
    assert (target["req_id"], target["uuid"]) == (owned_part_req_id("src", "t"), 11)
    assert draft["dst_units"] == [f"u{(3 + k) % 8}" for k in range(8)]
    assert draft["transfer_pool_tags"] == [owner_draft_tag(TAG_MM3_DRAFT, 3)]
    assert draft["dst_device_block_ids"] == [5, 0, 77]
    assert draft["dst_block_counts"] == [3]
    assert (draft["req_id"], draft["uuid"]) == (
        owned_part_req_id("src", "d"),
        owned_part_uuid(11, "d"),
    )
    # Every rank is a draft destination: it waits for its native terminal.
    assert not worker._stage3_nonowner_loads
    # Rank 0 is not the owner (3): it awaits the draft part only.
    assert worker._stage3_owned_parts["dst"][0] == {owned_part_req_id("src", "d")}


def test_decode_flat_slab_draft_part_takes_view_rows(mm3_env):
    """Flat slab pools (``kv_rank_draft_slab_flat_pools``): the draft part
    names the owner's slab tag at the engine blocks' view rows
    (``owner_slab_rows``: page * 8 + owner); the target part keeps the
    owner-local ids and the units keep the owner-first rotation."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owner_draft_tag,
    )

    _, captured = _draft_submit(mm3_env, slabs=True, flat=True)
    target, draft = captured
    assert target["dst_units"] == ["u3"]
    assert target["dst_device_block_ids"] == [5, 0, 77] * 3
    assert draft["dst_units"] == [f"u{(3 + k) % 8}" for k in range(8)]
    assert draft["transfer_pool_tags"] == [owner_draft_tag(TAG_MM3_DRAFT, 3)]
    assert draft["dst_device_block_ids"] == [5 * 8 + 3, 0 * 8 + 3, 77 * 8 + 3]
    assert draft["dst_block_counts"] == [3]


def test_draft_slab_knobs_default_off():
    cfg = types.SimpleNamespace
    for fn, key in (
        (tc._kv_rank_draft_slab_flat_pools, "kv_rank_draft_slab_flat_pools"),
        (tc._kv_rank_draft_slab_full_mirror, "kv_rank_draft_slab_full_mirror"),
    ):
        assert not fn(cfg(additional_config=None))
        assert not fn(cfg(additional_config={}))
        for on in (True, "true", "1", "on"):
            assert fn(cfg(additional_config={key: on}))
        for off in (False, "false", "0", "off"):
            assert not fn(cfg(additional_config={key: off}))


def test_decode_owned_parts_fold_native_terminals(mm3_env):
    """The owner reports the request once both parts are terminal, failed
    if either failed; a non-owner on its draft part alone."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import owned_part_req_id

    t, d = owned_part_req_id("src", "t"), owned_part_req_id("src", "d")
    owner = _consumer_worker(mm3_env, 3)
    owner._track_stage3_owned_parts("dst", "src", owner=3)
    assert owner._fold_stage3_owned_parts([t], []) == ([], [])
    assert owner._fold_stage3_owned_parts([], [d]) == ([], [d])
    assert owner._stage3_destination_request_id(d) == "dst"
    assert owner._fold_stage3_owned_parts([t, d], []) == ([], [])  # replays
    owner._track_stage3_owned_parts("dst2", "src2", owner=3)
    t2, d2 = owned_part_req_id("src2", "t"), owned_part_req_id("src2", "d")
    assert owner._fold_stage3_owned_parts([d2, t2, "other"], []) == ([t2, "other"], [])
    other = _consumer_worker(mm3_env, 0)
    other._track_stage3_owned_parts("dst", "src", owner=3)
    assert other._fold_stage3_owned_parts([d], []) == ([d], [])
    other._drop_stage3_owned_parts("dst", "src")
    assert not other._stage3_owned_parts
    assert other._stage3_destination_request_id(t) is None
    assert other._stage3_destination_request_id(d) is None


def test_decode_owned_draft_part_failure_is_post_arm(mm3_env):
    """A failure of the draft part's call, after the target part was
    accepted, is never classified as a pre-arm failure."""
    worker = _consumer_worker(mm3_env, 0)
    calls = []

    def _start(_facade, **kwargs):
        calls.append(kwargs["req_id"])
        raise RuntimeError("Missing producer block registration for req_id=x")

    facade = types.SimpleNamespace(start_transfer=lambda **kw: calls.append(kw["req_id"]) or True)
    mm3_env.setattr(worker, "_start_stage3_transfer_with_d5_retry", _start)
    task = tc._Stage3SubmitTask(
        pending=types.SimpleNamespace(destination_req_id="dst"),
        skip_tokens=0, fa_skip_bytes=0, source_units=8, facade=facade,
        call_kwargs={"req_id": "a.own-t", "src_controller_address": "p:1"},
        retry_inline=False, extra_calls=({"req_id": "a.own-d"},),
    )  # fmt: skip
    outcome = worker._execute_stage3_submit(task)
    assert calls == ["a.own-t", "a.own-d"]
    assert outcome.armed and outcome.error is not None
    # Without a later part nothing is armed by a failing first call.
    task = dataclasses.replace(task, extra_calls=())
    facade.start_transfer = lambda **kw: (_ for _ in ()).throw(RuntimeError("boom"))
    outcome = worker._execute_stage3_submit(task)
    assert not outcome.armed and outcome.error is not None


def test_producer_registers_owned_parts_and_folds_them(mm3_env):
    """With a draft the producer registers the draft part, then the target
    part, each under its own ID and uuid, and reports the base request
    finished sending once both are terminal."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owned_part_req_id,
        owned_part_uuid,
    )

    worker = tc.TPURaidenConnectorWorker(_with_draft(_producer_config()))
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
    draft, target = facade.calls
    t, d = owned_part_req_id("r", "t"), owned_part_req_id("r", "d")
    assert (draft["req_id"], draft["uuid"]) == (d, owned_part_uuid(7, "d"))
    assert (target["req_id"], target["uuid"]) == (t, 7)
    assert [reg.tag for reg in draft["pool_spans"]] == [TAG_MM3_DRAFT]
    assert [reg.tag for reg in target["pool_spans"]] == list(GEOMETRY)
    assert set(worker._stage3_registered_sends) == {t, d}
    # A replay of the send registers nothing new.
    worker._register_stage3_request_row_spans(meta)
    assert len(facade.calls) == 2
    assert worker._stage3_fold_chunk_terminals({t}) == set()
    assert worker._stage3_fold_chunk_terminals({d}) == {"r"}
    assert "r" not in worker._stage3_chunked_sends


def test_decode_draft_submit_without_slabs_refuses_duplicate_units(mm3_env):
    """Without draft slabs the owner's unit would be listed twice; the load
    raises before the native controller would refuse it."""
    with pytest.raises(RuntimeError, match="destination unit twice"):
        _draft_submit(mm3_env, slabs=False)


def test_rotate_owned_draft_units():
    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        PoolByteSpan,
        PoolSpanRegistration,
    )
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owner_draft_tag,
    )

    spans = tuple(
        PoolByteSpan(0, 0, 0, 64 * r, 64, dst_unit_ordinal=1 + r) for r in range(8)
    )
    plain = PoolSpanRegistration(TAG_MM3_DRAFT, (1,), spans, 512, 1)
    assert tc._rotate_owned_draft_units(plain, 8) is plain
    for o in range(8):
        reg = dataclasses.replace(plain, tag=owner_draft_tag(TAG_MM3_DRAFT, o))
        out = tc._rotate_owned_draft_units(reg, 8)
        # rank r (offset 64 r) at ordinal (r - o) mod 8; dst unit (o + ord) % 8 == r
        assert [(s.dst_offset_bytes // 64, s.dst_unit_ordinal) for s in out.spans] == [
            (r, (r - o) % 8) for r in range(8)
        ]
    bad = dataclasses.replace(
        plain,
        tag=owner_draft_tag(TAG_MM3_DRAFT, 0),
        spans=(dataclasses.replace(spans[0], dst_unit_ordinal=0),),
    )
    with pytest.raises(ValueError, match="not 1 \\+ rank"):
        tc._rotate_owned_draft_units(bad, 8)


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


# ---------------------------------------------------------------------------
# Pipeline producer: spans, draft geometry, fingerprint
# ---------------------------------------------------------------------------


def test_head_major_draft_matches_the_dcp_producer_draft():
    """A pipeline stage's head-major page b (head h at chunk h) lands
    exactly where the DCP 8 producer's slot of (b, h) does: per (b, h, k)
    the same unit, offset and size."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
        lower_request_owned_draft_spans,
        lower_request_owned_head_major_draft_spans,
    )

    chunk, heads, hr, split = 8192, 4, 2, 4
    num_tokens = 8 * PAGE * 2 + 3 * PAGE + 5  # 20 pages
    pages = 20
    dcp_dst = {}
    for rank in range(DCP):
        h, _ = divmod(rank, hr)
        reg = lower_request_owned_draft_spans(
            tag="mm3.draft", num_tokens=num_tokens, page_tokens=PAGE,
            src_dcp_size=DCP, transfer_rank=rank, head_ranks=hr, split=split,
            live_bytes_per_block=4 * split * chunk, block_ids=[40, 41, 42],
            unit_base=1,
        )  # fmt: skip
        for sp in reg.spans:
            slot, rem = divmod(sp.src_offset_bytes, split * chunk)
            b = sp.src_block_ordinal * DCP + slot * hr + rank % hr
            dcp_dst[(b, h, rem // chunk)] = (
                sp.dst_unit_ordinal, sp.dst_offset_bytes, sp.size_bytes,
            )  # fmt: skip
    reg = lower_request_owned_head_major_draft_spans(
        tag="mm3.draft", num_tokens=num_tokens, page_tokens=PAGE, num_heads=heads,
        head_ranks=hr, split=split, live_bytes_per_block=heads * split * chunk,
        block_ids=list(range(100, 100 + pages)), unit_base=1,
    )  # fmt: skip
    assert reg.dst_space_version == 1 and reg.block_ids[0] == 100
    pp_dst = {}
    for sp in reg.spans:
        h, rem = divmod(sp.src_offset_bytes, split * chunk)
        key = (sp.src_block_ordinal, h, rem // chunk)
        assert key not in pp_dst
        pp_dst[key] = (sp.dst_unit_ordinal, sp.dst_offset_bytes, sp.size_bytes)
    assert pp_dst == dcp_dst
    assert reg.declared_bytes == pages * heads * split * chunk
    with pytest.raises(ValueError, match="complete request page set"):
        lower_request_owned_head_major_draft_spans(
            tag="t", num_tokens=num_tokens, page_tokens=PAGE, num_heads=heads,
            head_ranks=hr, split=split, live_bytes_per_block=heads * split * chunk,
            block_ids=[1], unit_base=1,
        )  # fmt: skip
    with pytest.raises(ValueError, match="heads of"):
        lower_request_owned_head_major_draft_spans(
            tag="t", num_tokens=PAGE, page_tokens=PAGE, num_heads=3,
            head_ranks=hr, split=split, live_bytes_per_block=4 * split * chunk,
            block_ids=[1], unit_base=1,
        )  # fmt: skip


# A pipeline stage's head-major draft page: 128 tokens x 4 heads (512
# token-heads, as the DCP producer's page) at 128 B per token-head; the
# decode's split page 64 token-heads.
PP_DRAFT, PP_D_DRAFT = (128, 1, 4, 128), (16, 1, 4, 128)


def test_pipeline_draft_geometry_and_fingerprint(mm3_env):
    mm3_env.setattr(tc, "_minimax_m3_draft_head_major", lambda _c: True)
    p = tc._request_owned_draft_geometry(
        _draft_manifest(PP_DRAFT), _with_draft(_pp_producer_config())
    )
    d = tc._request_owned_draft_geometry(
        _draft_manifest(PP_D_DRAFT, 3, draft_blocks=24), _with_draft(_consumer_config())
    )
    assert (p.head_ranks, p.split, p.page_token_heads) == (2, 4, 512)
    assert (d.head_ranks, d.split, d.page_token_heads) == (2, 4, 64)
    # Head ranks follow destination_kv_rank_partitions, not the stage's DCP.
    tc._check_minimax_m3_pipeline_pools(
        _draft_manifest(PP_DRAFT), _with_draft(_pp_producer_config())
    )
    with pytest.raises(ValueError, match="must divide"):
        tc._request_owned_draft_geometry(
            _draft_manifest(PP_DRAFT), _with_draft(_pp_producer_config(), heads=3)
        )


def _subset_manifest(layers, draft):
    """A pipeline stage's per-layer pools: ``layers`` of 4 plus the draft."""
    import torch

    caches = minimax_m3_named_kv_caches(
        num_blocks=8, num_layers=4, num_draft_layers=0, dcp_kv_heads=4,
        shared_scales=1,
    )  # fmt: skip
    keep = {
        n: t
        for n, t in caches.items()
        if any(n.startswith(f"model.layers.{i}.") for i in layers)
    }
    if draft:
        keep["model.layers.4.self_attn.attn"] = torch.zeros(
            (8, *PP_DRAFT), dtype=torch.float8_e4m3fn
        )
    return rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=keep, raw_tensors=(), block_size_tokens=PAGE,
        per_layer_tags=True,
    )  # fmt: skip


def test_fingerprint_pairs_pipeline_stages_with_request_owned_decode():
    import torch

    caches = minimax_m3_named_kv_caches(
        num_blocks=3, num_layers=4, num_draft_layers=0, dcp_kv_heads=4,
        shared_scales=1,
    )  # fmt: skip
    caches["model.layers.4.self_attn.attn"] = torch.zeros(
        (24, *PP_D_DRAFT), dtype=torch.float8_e4m3fn
    )
    decode = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=caches, raw_tensors=(), block_size_tokens=PAGE,
        per_layer_tags=True,
    )  # fmt: skip
    fp_d, payload = _fp(
        decode, tp=8, dcp=1, request_owned=True, layer_subset=True,
        draft_page_token_heads=64,
    )  # fmt: skip
    assert payload["request_owned"] is True and payload["layer_subset"] is True
    assert "mm3.draft" not in payload["layouts"]
    stages = [
        _fp(
            _subset_manifest(layers, draft), tp=1, dcp=1, request_owned=True,
            layer_subset=True, draft_page_token_heads=512,
        )[0]  # fmt: skip
        for layers, draft in (((0, 1), False), ((2,), False), ((3,), True))
    ]
    assert set(stages) == {fp_d}
    # Neither mode alone pairs with it.
    assert _fp(decode, tp=8, dcp=1, request_owned=True, draft_page_token_heads=64)[
        0
    ] != fp_d
    assert _fp(decode, tp=8, dcp=1, layer_subset=True)[0] != fp_d
    # The draft page must still be whole token-heads.
    with pytest.raises(ValueError, match="token-heads"):
        _fp(
            _subset_manifest((3,), True), tp=1, dcp=1, request_owned=True,
            layer_subset=True, draft_page_token_heads=300,
        )  # fmt: skip


def test_pipeline_stage_registers_whole_pages_and_head_major_draft(mm3_env):
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        layer_tag,
    )

    mm3_env.setenv("TPU_RAIDEN_POOL_TAGS_PER_LAYER", "1")
    worker = tc.TPURaidenConnectorWorker(_pp_producer_config())
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 512)
    kv, draft = layer_tag(TAG_MM3_KV, 58), layer_tag(TAG_MM3_DRAFT, 60)
    worker._stage3_row_geometry = {kv: (65536, 65536), draft: (65536, 65536)}
    facade = _Facade()
    mm3_env.setattr(worker, "_require_stage3_controller", lambda: (facade, "x:1"))
    # The last stage: transfer rank 7 of 8, which must not shift its pages.
    mm3_env.setattr(worker, "_local_raiden_transfer_rank", lambda: 7)
    mm3_env.setattr(worker, "_raiden_transfer_parallelism", lambda: 8)
    worker._raiden_work_unit = types.SimpleNamespace(rank=7)
    meta = tc.TPUConnectorMetadata()
    num_tokens = 3 * PAGE + 1  # 4 pages
    meta.reqs_to_send["r"] = types.SimpleNamespace(
        uuid=7, local_block_ids=[40, 41, 42, 43], num_tokens=num_tokens,
        expiration_time=1e20,
    )  # fmt: skip
    worker._register_stage3_request_row_spans(meta)
    (call,) = facade.calls
    assert call["block_ids"] == [40, 41, 42, 43]
    target, drafts = call["pool_spans"]
    assert target.tag == kv and drafts.tag == draft
    assert [
        (s.src_block_ordinal, s.dst_offset_bytes, s.size_bytes, s.dst_unit_ordinal)
        for s in target.spans
    ] == [(c, c * 65536, 65536, 0) for c in range(4)]
    # 4 pages x 4 heads x split 4, to head units 1..8.
    assert len(drafts.spans) == 64
    assert {s.dst_unit_ordinal for s in drafts.spans} == set(range(1, 9))
    assert {s.size_bytes for s in drafts.spans} == {4096}


def test_tp_producer_parts_pass_the_controller_rules(mm3_env):
    """A DCP 8 producer's part registrations (all 8 ranks, owner draft slab
    tags) and the decode's two transfers of the same request pass the CPU
    model of the controller's preconditions (`raiden_controller_rules`)."""
    from tests.distributed.raiden_controller_rules import check_transfers
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owner_draft_tag,
    )

    draft_tags = [owner_draft_tag(TAG_MM3_DRAFT, o) for o in range(8)]
    regs = []
    for rank in range(8):
        worker = tc.TPURaidenConnectorWorker(_with_draft(_producer_config()))
        worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 512)
        worker._stage3_row_geometry = {
            **GEOMETRY,
            **{t: (131072, 131072) for t in draft_tags},
        }
        facade = _Facade()
        mm3_env.setattr(worker, "_require_stage3_controller", lambda f=facade: (f, "x:1"))
        mm3_env.setattr(worker, "_local_raiden_transfer_rank", lambda r=rank: r)
        mm3_env.setattr(worker, "_raiden_transfer_parallelism", lambda: 8)
        worker._raiden_work_unit = f"s{rank}"
        meta = tc.TPUConnectorMetadata()
        meta.reqs_to_send["src"] = types.SimpleNamespace(
            uuid=11, local_block_ids=[40], num_tokens=3 * PAGE, expiration_time=1e20
        )
        worker._register_stage3_request_row_spans(meta)
        for call in facade.calls:
            regs.append(
                {
                    "req_id": call["req_id"],
                    "uuid": call["uuid"],
                    "unit": call["unit"],
                    "block_ids": list(call["block_ids"]),
                    "pool_spans": [
                        {
                            "tag": r.tag,
                            "declared_bytes": r.declared_bytes,
                            "dst_space_version": r.dst_space_version,
                            "spans": [
                                [
                                    s.dst_unit_ordinal, s.dst_offset_bytes, s.size_bytes,
                                    s.src_block_ordinal, s.src_offset_bytes, s.count,
                                    s.src_stride_bytes, s.dst_stride_bytes, s.dst_block_index,
                                ]  # fmt: skip
                                for s in r.spans
                            ],
                        }
                        for r in call["pool_spans"]
                    ],
                }
            )
    _, calls = _draft_submit(mm3_env, slabs=True)
    transfers = [
        {
            "req_id": c["req_id"],
            "uuid": c["uuid"],
            "src_units": [f"s{r}" for r in range(8)],
            "dst_units": c["dst_units"],
            "tags": c["transfer_pool_tags"],
            "dst_blocks": c["dst_device_block_ids"],
            "dst_counts": c["dst_block_counts"],
        }
        for c in calls
    ]
    live = {**{t: g[0] for t, g in GEOMETRY.items()}, **{t: 16384 for t in draft_tags}}
    check_transfers(transfers, regs, live)


# ---------------------------------------------------------------------------
# Chunked owned split on the decode: chunks of a request-owned pull with a
# DSpark draft (no packed staging), paced by rank 0's per-source window
# ---------------------------------------------------------------------------

# 10 decode pages in 5 chunks of 2 pages (the last 1 page + 5 tokens).
OC_TOKENS, OC_CHUNK = 9 * PAGE + 5, 2 * PAGE
OC_BLOCKS = list(range(300, 310))  # owner 3's partition (100 pages per rank)


class _Broadcast:
    """A TP group whose rank 0 broadcast_object call is replayed to the
    other ranks, in order."""

    world_size = 8

    def __init__(self):
        self.sent = []
        self.read = {}

    def bind(self, rank):
        group = self

        class _Rank:
            world_size = 8

            def broadcast_object(self, obj, src=0):
                assert src == 0
                if rank == 0:
                    group.sent.append(obj)
                    return obj
                k = group.read.get(rank, 0)
                group.read[rank] = k + 1
                return group.sent[k]

        return _Rank()


def _oc_meta(**kw):
    return dataclasses.replace(
        _load_meta(OC_BLOCKS), num_tokens=OC_TOKENS, chunk_tokens=OC_CHUNK, **kw
    )


def _oc_worker(mm3_env, tp_rank, *, window=2, group=None):
    worker = _consumer_worker(mm3_env, tp_rank)
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 64)
    worker._stage3_owned_slabs = 8
    worker._stage3_owned_chunk_window = window
    assert worker._stage3_packed is None and worker._stage3_owned_split()
    if group is not None:
        mm3_env.setattr(worker, "_stage3_tp_group", lambda: group.bind(tp_rank))
    worker.dispatched = []
    worker.released = []
    mm3_env.setattr(
        worker,
        "_dispatch_one_stage3_load",
        lambda **kw: worker.dispatched.append(
            (kw["destination_req_id"], kw["req_meta"].source_req_id,
             kw["req_meta"].uuid, kw["dst_transfer_blocks"])
        ),
    )  # fmt: skip
    mm3_env.setattr(
        worker,
        "_stage3_release_producer_registration",
        lambda dest, meta, synchronous=False, keys=None: worker.released.append(
            (dest, keys)
        ),
    )
    return worker


def _oc_submit(worker, dst="dst", **kw):
    meta = tc.TPUConnectorMetadata()
    meta.reqs_to_load[dst] = _oc_meta(**kw)
    worker._submit_stage3_loads(meta, engine=None, synchronous=False)


def _oc_terminal(worker, chunk_id, failed=False):
    worker._stage3_terminal_loads.add(chunk_id)
    (worker._failed_recving if failed else worker._done_recving).add(chunk_id)


def _oc_step(worker):
    """get_finished's chunk tail: settle, pump, settle."""
    worker._settle_stage3_chunked_loads()
    if worker._stage3_owned_chunk_queue:
        worker._pump_stage3_owned_chunks()
        worker._settle_stage3_chunked_loads()


def test_owned_chunk_window_knob():
    cfg = _consumer_config()
    assert tc._stage3_owned_chunk_inflight(cfg) == 2
    cfg.additional_config["stage3_owned_chunk_inflight"] = 6
    assert tc._stage3_owned_chunk_inflight(cfg) == 6
    cfg.additional_config["stage3_owned_chunk_inflight"] = 0
    assert tc._stage3_owned_chunk_inflight(cfg) == 2


def test_scheduler_takes_chunked_pulls_for_the_owned_split(mm3_env):
    """A request-owned decode with a draft admits chunk params without
    packed staging; without a draft (no split) it still refuses them."""
    params = dict(
        dst_kv_rank_partitions=8, num_tokens=3 * 4096 + 7,
        stage3_chunk_tokens=4096, stage3_chunk_count=4,
    )  # fmt: skip
    req = types.SimpleNamespace(request_id="dst-1", num_prompt_tokens=3 * 4096 + 8)
    sched = tc.TPURaidenConnectorScheduler(_with_draft(_consumer_config()))
    assert sched._stage3_chunked_pull_supported()
    assert sched._validate_load_params(req, _load_params(**params)) is None
    plain = tc.TPURaidenConnectorScheduler(_consumer_config())
    assert not plain._stage3_chunked_pull_supported()
    err = plain._validate_load_params(req, _load_params(req_id="src-2", **params))
    assert err is not None and "chunked" in err


def test_owned_chunks_paced_by_the_window_and_folded(mm3_env):
    """Chunk k pulls ``{src}.c{k}`` (uuid + k) into its own blocks at the
    owner's local ids as two parts; at most ``window`` chunks are in flight
    per source; the request reports done once every chunk is."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import chunk_plan
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import owned_part_req_id

    worker = _oc_worker(mm3_env, 3)
    _oc_submit(worker)
    chunks = [chunk_plan.chunk_req_id("dst", k) for k in range(5)]
    assert worker.dispatched == [
        (chunks[k], f"src.c{k}", 11 + k, [2 * k, 2 * k + 1]) for k in range(2)
    ]
    assert [q.chunk_id for q in worker._stage3_owned_chunk_queue] == chunks[2:]
    # The owner awaits both parts of each dispatched chunk.
    assert worker._stage3_owned_parts[chunks[1]][0] == {
        owned_part_req_id("src.c1", "t"),
        owned_part_req_id("src.c1", "d"),
    }
    assert worker._stage3_destination_request_id("src.c1.own-d") == chunks[1]
    _oc_step(worker)
    assert len(worker.dispatched) == 2  # no room yet
    _oc_terminal(worker, chunks[1])
    _oc_step(worker)
    assert [d[0] for d in worker.dispatched] == chunks[:3]
    assert chunks[1] not in worker._stage3_owned_parts
    assert worker._stage3_destination_request_id("src.c1.own-d") is None
    for chunk_id in (chunks[0], chunks[2]):
        _oc_terminal(worker, chunk_id)
    _oc_step(worker)
    assert [d[0] for d in worker.dispatched] == chunks
    assert worker.dispatched[-1][3] == [8, 9]
    assert "dst" not in worker._done_recving
    for chunk_id in chunks[3:]:
        _oc_terminal(worker, chunk_id)
    _oc_step(worker)
    assert "dst" in worker._done_recving and "dst" in worker._stage3_terminal_loads
    assert not worker._stage3_chunked and not worker._stage3_chunk_inflight
    assert not worker._stage3_owned_parts and not worker.released


def test_owned_chunk_failure_drops_queued_chunks_on_every_rank(mm3_env):
    """Rank 0 sees a chunk fail: it drops the queued chunks, cancels both
    part registrations of each, and broadcasts the drop, so a rank whose
    chunks all succeeded fails the request too and every rank keeps the
    same queue and submit sequence."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        owned_part_req_id,
        owned_part_uuid,
    )

    group = _Broadcast()
    leader = _oc_worker(mm3_env, 0, group=group)
    follower = _oc_worker(mm3_env, 3, group=group)
    for worker in (leader, follower):
        _oc_submit(worker)
    assert leader.dispatched == follower.dispatched
    _oc_terminal(leader, "dst.c0", failed=True)
    _oc_terminal(follower, "dst.c0")
    for worker in (leader, follower):
        _oc_step(worker)
        assert not worker._stage3_owned_chunk_queue
    assert leader.dispatched == follower.dispatched
    assert len(leader.dispatched) == 2
    dropped = [f"dst.c{k}" for k in (2, 3, 4)]
    assert [dest for dest, _ in leader.released] == ["dst.c0", *dropped]
    assert leader.released[1][1] == [
        (owned_part_req_id("src.c2", "t"), owned_part_uuid(13, "t")),
        (owned_part_req_id("src.c2", "d"), owned_part_uuid(13, "d")),
    ]
    assert not follower.released
    for worker in (leader, follower):
        _oc_terminal(worker, "dst.c1")
        _oc_step(worker)
        assert "dst" in worker._failed_recving
        assert worker._failed_block_ids >= set(OC_BLOCKS)
        assert not worker._stage3_chunked


def test_owned_chunks_of_an_aborted_request_are_dropped(mm3_env):
    worker = _oc_worker(mm3_env, 0)
    _oc_submit(worker)
    worker._stage3_finished_loads_pending_cleanup.add("dst")
    worker._stop_stage3_chunked_loads()
    _oc_step(worker)
    assert not worker._stage3_owned_chunk_queue
    assert [dest for dest, _ in worker.released] == [f"dst.c{k}" for k in (2, 3, 4)]
    for chunk_id in ("dst.c0", "dst.c1"):
        _oc_terminal(worker, chunk_id)
    _oc_step(worker)
    assert "dst" in worker._stage3_terminal_loads
    assert "dst" not in worker._done_recving | worker._failed_recving
    assert len(worker.dispatched) == 2


def test_owned_chunked_release_names_both_parts_of_each_chunk(mm3_env):
    """Releasing a chunked owned pull (or its skipped chunks) cancels both
    part registrations of each chunk."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import chunk_plan
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        owned_part_req_id,
        owned_part_uuid,
    )

    worker = _consumer_worker(mm3_env, 0)
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 64)
    worker._stage3_owned_slabs = 8
    cancelled = []
    worker._stage3_source_facades["p:1"] = types.SimpleNamespace(
        cancel_request_blocks_if_unclaimed=lambda **kw: cancelled.append(
            (kw["req_id"], kw["uuid"])
        )
    )
    worker._stage3_release_producer_registration("dst", _oc_meta(), synchronous=True)
    assert cancelled == [
        (owned_part_req_id(f"src.c{k}", part), owned_part_uuid(11 + k, part))
        for k in range(5)
        for part in ("t", "d")
    ]
    cancelled.clear()
    worker._stage3_release_producer_registration(
        "dst", _oc_meta(), synchronous=True,
        keys=[(chunk_plan.chunk_req_id("src", 0), chunk_plan.chunk_uuid(11, 0))],
    )  # fmt: skip
    assert cancelled == [
        (owned_part_req_id("src.c0", "t"), 11),
        (owned_part_req_id("src.c0", "d"), owned_part_uuid(11, "d")),
    ]


def test_owned_chunked_pull_beats_the_receive_timeout(mm3_env):
    """CPU repro of the j-614e70e9 '.own-d' resets: the producer serves
    ~3.8k tokens/s per source, shared by the transfers in flight, and each
    transfer must finish within the receive timeout (60 s) of its submit.
    As one transfer pair a 308k-token prompt needs ~81 s and fails; pulled
    as 4096-token chunks, 2 at a time (the default window), every chunk
    finishes in ~2.2 s and the request completes in the same ~81 s."""
    rate, timeout, chunk = 3800.0, 60.0, 4096
    tokens = 308_000
    assert tokens / rate > timeout  # the whole pair misses its deadline
    pages = -(-tokens // PAGE)
    window = tc._stage3_owned_chunk_inflight(_consumer_config())
    worker = _oc_worker(mm3_env, 3, window=window)
    worker._stage3_owned_pages_per_rank = pages + 100
    meta = tc.TPUConnectorMetadata()
    blocks = [3 * worker._stage3_owned_pages_per_rank + b for b in range(pages)]
    meta.reqs_to_load["dst"] = dataclasses.replace(
        _load_meta(blocks), num_tokens=tokens, chunk_tokens=chunk
    )
    now = 0.0
    inflight = {}  # chunk id -> [remaining tokens, submit time]
    durations = []

    def admit():
        for dest, *_ in worker.dispatched[len(durations) + len(inflight) :]:
            k = int(dest.rsplit(".c", 1)[1])
            inflight[dest] = [min(chunk, tokens - k * chunk), now]

    worker._submit_stage3_loads(meta, engine=None, synchronous=False)
    admit()
    dt = 0.05
    while "dst" not in worker._stage3_terminal_loads:
        assert now < 200, "stalled"
        share = rate * dt / max(1, len(inflight))
        now += dt
        for dest in list(inflight):
            inflight[dest][0] -= share
            if inflight[dest][0] <= 0:
                durations.append(now - inflight.pop(dest)[1])
                assert durations[-1] < timeout, dest
                _oc_terminal(worker, dest)
        _oc_step(worker)
        admit()
    assert "dst" in worker._done_recving
    assert len(durations) == -(-tokens // chunk) == 76
    assert max(durations) < 2 * chunk / rate + 1.0
    assert tokens / rate - 1.0 < now < tokens / rate + 2.0


def _registration_dump(call):
    """A facade call in the `raiden_controller_rules` registration format."""
    return {
        "req_id": call["req_id"],
        "uuid": call["uuid"],
        "unit": call["unit"],
        "block_ids": list(call["block_ids"]),
        "pool_spans": [
            {
                "tag": r.tag,
                "declared_bytes": r.declared_bytes,
                "dst_space_version": r.dst_space_version,
                "spans": [
                    [
                        s.dst_unit_ordinal, s.dst_offset_bytes, s.size_bytes,
                        s.src_block_ordinal, s.src_offset_bytes, s.count,
                        s.src_stride_bytes, s.dst_stride_bytes, s.dst_block_index,
                    ]  # fmt: skip
                    for s in r.spans
                ],
            }
            for r in call["pool_spans"]
        ],
    }


# ---------------------------------------------------------------------------
# Chunked owned split (pp_stage3_pull_chunk_tokens on a request-owned decode
# with a DSpark draft): every chunk registers as its own two parts
# ---------------------------------------------------------------------------

# 2 whole 1024-token chunks (one DCP 8 scheduler block each) and a 385-token
# tail: 20 decode pages of PAGE tokens.
CHUNK = PAGE * DCP
CHUNKED_TOKENS = 2 * CHUNK + 3 * PAGE + 1


def _chunked_producer(mm3_env, rank, facade, draft_tags):
    worker = tc.TPURaidenConnectorWorker(_with_draft(_producer_config()))
    worker._stage3_owned_draft = tc._RequestOwnedDraft(2, 4, 512)
    worker._stage3_row_geometry = {
        **GEOMETRY,
        **{t: (131072, 131072) for t in draft_tags},
    }
    worker._stage3_pull_chunk_tokens = CHUNK
    mm3_env.setattr(worker, "_require_stage3_controller", lambda: (facade, "x:1"))
    mm3_env.setattr(worker, "_local_raiden_transfer_rank", lambda: rank)
    mm3_env.setattr(worker, "_raiden_transfer_parallelism", lambda: 8)
    worker._raiden_work_unit = f"s{rank}"
    return worker


def _chunked_send(uuid=11):
    meta = tc.TPUConnectorMetadata()
    meta.reqs_to_send["src"] = types.SimpleNamespace(
        uuid=uuid, local_block_ids=[40, 41, 42], num_tokens=CHUNKED_TOKENS,
        expiration_time=1e20,
    )  # fmt: skip
    return meta


def test_producer_registers_each_chunk_as_two_parts_with_chained_ttl(mm3_env):
    """Each chunk k registers ``{req}.c{k}.own-t`` (uuid + k) then
    ``{req}.c{k}.own-d`` (that ^ bit 62) over its own scheduler blocks and
    tokens; only the lowest live part's TTL runs; the base request reports
    finished sending once all 2N parts are terminal."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import chunk_plan
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owned_part_req_id,
        owned_part_uuid,
        owner_draft_tag,
    )

    draft_tags = [owner_draft_tag(TAG_MM3_DRAFT, o) for o in range(8)]
    facade = _Facade()
    worker = _chunked_producer(mm3_env, 5, facade, draft_tags)
    worker._register_stage3_request_row_spans(_chunked_send())
    keys = [
        (
            owned_part_req_id(chunk_plan.chunk_req_id("src", k), part),
            owned_part_uuid(chunk_plan.chunk_uuid(11, k), part),
        )
        for k in range(3)
        for part in ("t", "d")
    ]
    assert [(c["req_id"], c["uuid"]) for c in facade.calls] == keys
    assert len({uuid for _, uuid in keys}) == 6
    # Rank 5 owns no page of the 4-page tail's target part: an empty
    # registration (D13); every rank holds draft heads of every page.
    assert [c["block_ids"] for c in facade.calls] == [[40], [40], [41], [41], [], [42]]
    for call in facade.calls[:4] + facade.calls[5:]:
        tags = [reg.tag for reg in call["pool_spans"]]
        assert tags == (draft_tags if call["req_id"].endswith(".own-d") else list(GEOMETRY))
    record = worker._stage3_chunked_sends["src"]
    assert record.chunk_ids == tuple(k for k, _ in keys)
    ttl = {k: worker._stage3_registered_sends[k].expiration_time for k, _ in keys}
    assert ttl[keys[0][0]] < float("inf")
    assert all(ttl[k] == float("inf") for k, _ in keys[1:])
    # A replay registers nothing new.
    worker._register_stage3_request_row_spans(_chunked_send())
    assert len(facade.calls) == 6
    # Out-of-order terminals: the chain arms the lowest live part.
    assert worker._stage3_fold_chunk_terminals({keys[1][0], keys[2][0]}) == set()
    assert worker._stage3_registered_sends[keys[3][0]].expiration_time == float("inf")
    assert worker._stage3_fold_chunk_terminals({keys[0][0]}) == set()
    assert worker._stage3_registered_sends[keys[3][0]].expiration_time < float("inf")
    assert worker._stage3_fold_chunk_terminals({k for k, _ in keys[3:]}) == {"src"}
    assert "src" not in worker._stage3_chunked_sends


def test_producer_chunks_must_be_whole_scheduler_blocks(mm3_env):
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import TAG_MM3_DRAFT

    worker = _chunked_producer(mm3_env, 0, _Facade(), [TAG_MM3_DRAFT])
    worker._stage3_pull_chunk_tokens = CHUNK + PAGE
    with pytest.raises(ValueError, match="scheduler block"):
        worker._register_stage3_request_row_spans(_chunked_send())


def test_producer_without_draft_does_not_chunk_row_spans(mm3_env):
    """Without the owned split (no draft) the row-span path registers whole."""
    facade = _Facade()
    worker = tc.TPURaidenConnectorWorker(_producer_config())
    worker._stage3_row_geometry = dict(GEOMETRY)
    worker._stage3_pull_chunk_tokens = CHUNK
    mm3_env.setattr(worker, "_require_stage3_controller", lambda: (facade, "x:1"))
    mm3_env.setattr(worker, "_local_raiden_transfer_rank", lambda: 0)
    mm3_env.setattr(worker, "_raiden_transfer_parallelism", lambda: 8)
    worker._raiden_work_unit = "s0"
    worker._register_stage3_request_row_spans(_chunked_send())
    assert [c["req_id"] for c in facade.calls] == ["src"]


def test_owned_split_chunk_tokens_key(mm3_env):
    """A request-owned split pipeline producer chunks per
    ``stage3_owned_chunk_tokens`` (default off), never per the packed plan
    knob pp_stage3_pull_chunk_tokens."""
    from vllm_torchtpu.platforms import pp_validation

    mm3_env.setattr(pp_validation, "pp_stage3_pull_chunk_tokens", lambda _c: 4096)
    cfg = _with_draft(_pp_producer_config())
    assert tc._stage3_pull_chunk_tokens(cfg) == 0
    cfg = _with_draft(_pp_producer_config(stage3_owned_chunk_tokens=8192))
    assert tc._stage3_pull_chunk_tokens(cfg) == 8192
    assert tc._stage3_pull_chunk_tokens(_pp_producer_config()) == 0
    with pytest.raises(ValueError, match="stage3_owned_chunk_tokens"):
        tc._stage3_pull_chunk_tokens(
            _with_draft(_pp_producer_config(stage3_owned_chunk_tokens=-1))
        )


def test_chunked_owned_parts_pass_the_controller_rules(mm3_env):
    """All 8 DCP producer ranks' chunk part registrations and the decode's
    per-chunk two-part transfers (each chunk a load of its own tokens into
    its own destination blocks, as `_submit_stage3_chunked_load` issues
    them) pass the controller rules model: one claim per part ID (D11),
    every tag on every destination unit with uniform extents (C6/C7/C9),
    declared bytes equal to the spans (D8)."""
    from tests.distributed.raiden_controller_rules import check_transfers
    from vllm_torchtpu.distributed.kv_transfer.raiden import chunk_plan
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owner_draft_tag,
    )

    draft_tags = [owner_draft_tag(TAG_MM3_DRAFT, o) for o in range(8)]
    regs = []
    for rank in range(8):
        facade = _Facade()
        worker = _chunked_producer(mm3_env, rank, facade, draft_tags)
        worker._register_stage3_request_row_spans(_chunked_send())
        regs.extend(_registration_dump(call) for call in facade.calls)
    assert len(regs) == 8 * 6
    pulled, skipped = chunk_plan.plan_chunks(
        req_id="src", uuid=11, num_tokens=CHUNKED_TOKENS, chunk_tokens=CHUNK,
        skip_tokens=0, block_tokens=PAGE,
    )  # fmt: skip
    assert not skipped and len(pulled) == 3
    blocks = list(range(300, 320))  # owner 3's partition (100 pages per rank)
    loads = {
        chunk_plan.chunk_req_id("dst", c.index): dataclasses.replace(
            _load_meta(blocks[c.block0 : c.block1]),
            uuid=c.uuid,
            source_req_id=c.req_id,
            num_tokens=c.num_tokens,
        )
        for c in pulled
    }
    worker, calls = _draft_submit(mm3_env, slabs=True, loads=loads)
    assert len(calls) == 6
    transfers = [
        {
            "req_id": c["req_id"],
            "uuid": c["uuid"],
            "src_units": [f"s{r}" for r in range(8)],
            "dst_units": c["dst_units"],
            "tags": c["transfer_pool_tags"],
            "dst_blocks": c["dst_device_block_ids"],
            "dst_counts": c["dst_block_counts"],
        }
        for c in calls
    ]
    live = {**{t: g[0] for t, g in GEOMETRY.items()}, **{t: 16384 for t in draft_tags}}
    check_transfers(transfers, regs, live)


def test_owned_chunks_tail_first(mm3_env):
    """stage3_chunk_tail_first: the decode queues and dispatches a pull's
    chunks last first, the producer's registration order."""
    from vllm_torchtpu.distributed.kv_transfer.raiden import chunk_plan

    worker = _oc_worker(mm3_env, 3)
    worker.vllm_config.kv_transfer_config.kv_connector_extra_config[
        "stage3_chunk_tail_first"
    ] = True
    _oc_submit(worker)
    chunks = [chunk_plan.chunk_req_id("dst", k) for k in range(5)]
    assert [d[0] for d in worker.dispatched] == [chunks[4], chunks[3]]
    assert worker.dispatched[0][1:] == ("src.c4", 15, [8, 9])
    assert [q.chunk_id for q in worker._stage3_owned_chunk_queue] == chunks[2::-1]
    for chunk_id in chunks[3:]:
        _oc_terminal(worker, chunk_id)
    _oc_step(worker)
    assert [d[0] for d in worker.dispatched] == chunks[::-1][:4]
    for chunk_id in chunks[1:3]:
        _oc_terminal(worker, chunk_id)
    _oc_step(worker)
    assert [d[0] for d in worker.dispatched] == chunks[::-1]
    _oc_terminal(worker, chunks[0])
    _oc_step(worker)
    assert "dst" in worker._done_recving and not worker.released


def test_decode_single_draft_tag_pulls_owner_zero_tag_in_rank_order(mm3_env):
    """stage3_draft_single_tag on flat slab pools: the draft part names owner
    0's slab tag (the producer registers only that one) at the request's view
    rows, to the units in rank order; the target part keeps the owner."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        TAG_MM3_DRAFT,
        owner_draft_tag,
    )

    _, captured = _draft_submit(mm3_env, slabs=True, flat=True, single=True)
    target, draft = captured
    assert target["dst_units"] == ["u3"]
    assert target["dst_device_block_ids"] == [5, 0, 77] * 3
    assert draft["dst_units"] == [f"u{k}" for k in range(8)]
    assert draft["transfer_pool_tags"] == [owner_draft_tag(TAG_MM3_DRAFT, 0)]
    assert draft["dst_device_block_ids"] == [5 * 8 + 3, 0 * 8 + 3, 77 * 8 + 3]



def test_decode_draft_landing_pulls_into_landing_rows_and_copies_on_terminal(mm3_env):
    """kv_rank_draft_landing: the draft part lands in free landing rows (one
    per slab view row); its native terminal copies them to the view rows and
    frees them, a failed terminal only frees them, and a part needing more
    rows than are free keeps the slab view rows."""
    from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
        OWNED_DRAFT_PART,
        owned_part_req_id,
    )

    worker, captured = _draft_submit(mm3_env, slabs=True, flat=True, landing=10)
    _, draft = captured
    assert draft["dst_device_block_ids"] == [7, 8, 9]  # landing rows, not 43/3/619
    part = owned_part_req_id("src", OWNED_DRAFT_PART)
    assert worker._stage3_draft_landing_rows[part] == ([7, 8, 9], [43, 3, 619])
    assert worker._stage3_draft_landing_free == list(range(7))
    copies = []
    mm3_env.setattr(
        worker, "_stage3_copy_landing", lambda src, dst: copies.append((src, dst))
    )
    # A restage keeps the part's rows.
    assert worker._stage3_land_draft_part(part, [43, 3, 619]) == [7, 8, 9]
    assert worker._stage3_draft_landing_free == list(range(7))
    worker._stage3_finish_landing(part, copy=True)
    assert copies == [([7, 8, 9], [43, 3, 619])]
    # Retired, not free, until every rank saw the terminal.
    assert worker._stage3_draft_landing_free == list(range(7))
    assert worker._stage3_draft_landing_retired == {part: [7, 8, 9]}
    worker._stage3_sync_landing(None)
    assert sorted(worker._stage3_draft_landing_free) == list(range(10))
    assert worker._stage3_draft_landing_rows == {}
    assert worker._stage3_draft_landing_retired == {}
    # A failed part frees without copying.
    rows = worker._stage3_land_draft_part("x.own-d", [1, 2])
    assert len(rows) == 2
    worker._stage3_finish_landing("x.own-d", copy=False)
    worker._stage3_sync_landing(None)
    assert len(copies) == 1 and len(worker._stage3_draft_landing_free) == 10
    # Too few free rows: the slab rows, nothing recorded.
    worker._stage3_draft_landing_free = [0]
    assert worker._stage3_land_draft_part("y.own-d", [5, 6]) == [5, 6]
    assert "y.own-d" not in worker._stage3_draft_landing_rows


def test_draft_landing_knob_default_off():
    from types import SimpleNamespace

    assert not tc._kv_rank_draft_landing(SimpleNamespace(additional_config=None))
    assert tc._kv_rank_draft_landing(
        SimpleNamespace(additional_config={"kv_rank_draft_landing": True})
    )


def test_draft_landing_frees_only_parts_terminal_on_every_rank(mm3_env):
    """Two ranks whose part terminals arrive in different orders keep
    identical free lists: rows free only for parts every rank retired."""
    import torch

    workers = []
    for _ in range(2):
        worker, _ = _draft_submit(mm3_env, slabs=True, flat=True, landing=10)
        worker._stage3_draft_landing_free = list(range(10))
        worker._stage3_draft_landing_rows = {}
        worker._stage3_draft_landing_retired = {}
        mm3_env.setattr(worker, "_stage3_copy_landing", lambda src, dst: None)
        workers.append(worker)
    for w in workers:
        assert w._stage3_land_draft_part("a.own-d", [1, 2, 3]) == [7, 8, 9]
        assert w._stage3_land_draft_part("b.own-d", [4, 5]) == [5, 6]
    w0, w1 = workers
    w0._stage3_finish_landing("a.own-d", copy=True)
    w1._stage3_finish_landing("b.own-d", copy=True)
    retired = [sorted(w._stage3_draft_landing_retired) for w in workers]

    def gather(out, obj, group=None):
        out[:] = retired

    mm3_env.setattr(torch.distributed, "all_gather_object", gather)
    group = types.SimpleNamespace(world_size=2, cpu_group=None)
    for w in workers:
        w._stage3_sync_landing(group)
    assert w0._stage3_draft_landing_free == w1._stage3_draft_landing_free == list(range(5))
    w0._stage3_finish_landing("b.own-d", copy=True)
    w1._stage3_finish_landing("a.own-d", copy=True)
    retired[:] = [sorted(w._stage3_draft_landing_retired) for w in workers]
    for w in workers:
        w._stage3_sync_landing(group)
    assert w0._stage3_draft_landing_free == w1._stage3_draft_landing_free
    assert sorted(w0._stage3_draft_landing_free) == list(range(10))
    assert w0._stage3_land_draft_part("c.own-d", [9]) == w1._stage3_land_draft_part(
        "c.own-d", [9]
    )
