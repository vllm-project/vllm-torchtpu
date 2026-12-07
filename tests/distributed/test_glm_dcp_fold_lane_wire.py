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
"""GLM DCP fold with one copy a page on the wire (TPU_RAIDEN_GLM_DCP_FOLD_WIRE=lane).

Producer rank r ships each page once, to decode TP rank r (lane r // D of
shard r % D), and every decode rank registers one landing block a group, the
same id on every lane. The spans replay through the planner's page split,
clip and per-unit coverage rules against that shared list, the lanes'
landings are folded by exchanging their slots (numpy), and every token must
sit where the decode writer reads it. The connector parts (admission, the
registration raiden receives, host staging, the dispatch of the lane
programs) run with mocks; no TPU runtime or transport is involved.
"""

import dataclasses
import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_lanes as gl
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold_push as gp
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_glm_dcp_fold_spans,
)

from .test_glm_dcp_fold import _writer_positions
from .test_glm_dcp_fold_connector import _unpin_switches
from .test_glm_dcp_identity import _dcp_worker
from .test_glm_dcp_spans import _global_span_pieces
from .test_tpu_connector import _MOD, _flush_stage3_submits

PAGE = 256
INTERLEAVE = 4
SRC_DCP = 16


# ---------------------------------------------------------------------------
# The lowering.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lanes", [2, 4, 8])
def test_lane_wire_lowering_names_one_unit_a_source_rank(lanes):
    live, pages = 1000, 3
    dst_dcp = SRC_DCP // lanes
    landed = {}
    for src_rank in range(SRC_DCP):
        registration = lower_glm_dcp_fold_spans(
            tag="mla.nope",
            num_tokens=pages * PAGE * SRC_DCP - 5,
            page_tokens=PAGE,
            src_dcp_size=SRC_DCP,
            dst_dcp_size=dst_dcp,
            src_rank=src_rank,
            live_bytes_per_block=live,
            block_ids=list(range(pages)),
            dst_shards=SRC_DCP,
            lane_wire=True,
        )
        assert {span.dst_unit_ordinal for span in registration.spans} == {src_rank}
        # One copy of each page: a quarter of the fold's g copies at lanes 4.
        assert registration.declared_bytes == pages * live
        for span in registration.spans:
            assert (span.dst_block_index, span.src_offset_bytes) == (0, 0)
            assert span.size_bytes == live
            key = (span.dst_unit_ordinal, span.dst_offset_bytes // live)
            assert key not in landed
            landed[key] = (src_rank, span.src_block_ordinal)
    # TP rank u gets ordinal j from producer rank u's page j: lane u // D of
    # shard u % D, the slot that rank's page takes in group j.
    assert landed == {(u, j): (u, j) for u in range(SRC_DCP) for j in range(pages)}


def test_lane_wire_lowering_fails_closed():
    kwargs = dict(
        tag="dsa.idx",
        num_tokens=5000,
        page_tokens=PAGE,
        src_dcp_size=16,
        dst_dcp_size=4,
        src_rank=3,
        live_bytes_per_block=33 * 4 * PAGE,
        block_ids=[7, 9],
        dst_shards=16,
        lane_wire=True,
    )
    lower_glm_dcp_fold_spans(**kwargs)
    for overrides, message in [
        (dict(one_lane=True), "exclusive"),
        # The decode's TP must equal the producer's DCP: one lane a slot.
        (dict(dst_shards=8), "TP size equal"),
        (dict(dst_shards=32), "TP size equal"),
    ]:
        with pytest.raises(ValueError, match=message):
            lower_glm_dcp_fold_spans(**{**kwargs, **overrides})


# ---------------------------------------------------------------------------
# The landing list a decode rank registers.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fold", [2, 4, 8])
@pytest.mark.parametrize("prefix_pages", [0, 1, 2, 3, 5, 9])
@pytest.mark.parametrize("last", [0, 1, 2, 3])
def test_lane_plan_lands_each_group_in_its_first_page_or_one_scratch(
    fold, prefix_pages, last
):
    """Every plan the scheduler emits under the lane wire, over every prefix
    and every prompt length mod the fold: one landing block a group, the
    block of its first page when that page is a target, else the one scratch
    block, which only the head group takes; the write lists as today's."""
    dst_page = PAGE * SRC_DCP // fold
    expected = 2 * fold + last + 1
    if prefix_pages >= expected:
        pytest.skip("prefix covers the request")
    num_tokens = expected * dst_page - 7
    head, tail = gf.fold_scratch_counts(
        fold=fold,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        prefix_pages=prefix_pages,
        lane_wire=True,
    )
    assert (head, tail) == (int(prefix_pages % fold > 0), 0)
    table = list(range(100, 100 + expected))
    scratch = list(range(900, 900 + head))
    kwargs = dict(
        fold=fold,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        request_block_ids=table,
        prefix_pages=prefix_pages,
    )
    plan = gf.plan_fold_load(**kwargs, scratch_block_ids=scratch, lane_wire=True)
    full_head, full_tail = gf.fold_scratch_counts(
        fold=fold,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        prefix_pages=prefix_pages,
    )
    today = gf.plan_fold_load(
        **kwargs, scratch_block_ids=list(range(800, 800 + full_head + full_tail))
    )
    skip_groups = prefix_pages // fold
    assert plan.wire_skip_pages == today.wire_skip_pages == fold * skip_groups
    assert [g.out for g in plan.groups] == [g.out for g in today.groups]
    assert plan.target_block_ids == today.target_block_ids
    landing = plan.landing_block_ids
    assert len(landing) == len(plan.groups) == -(-expected // fold) - skip_groups
    for index, (group, block) in enumerate(zip(plan.groups, landing, strict=True)):
        first = fold * (skip_groups + index)
        assert group.land == (block,) + (gf.NO_TARGET,) * (fold - 1)
        if first >= prefix_pages:
            assert block == table[first] == group.out[0]
        else:
            assert index == 0 and block == scratch[0]


def test_lane_plan_refuses_a_wrong_lease():
    kwargs = dict(
        fold=4,
        num_tokens=13 * 1024 - 7,
        dst_page_tokens=1024,
        request_block_ids=list(range(100, 113)),
        prefix_pages=5,
        lane_wire=True,
    )
    gf.plan_fold_load(**kwargs, scratch_block_ids=[900])
    with pytest.raises(ValueError, match="needs 1 scratch"):
        gf.plan_fold_load(**kwargs, scratch_block_ids=[900, 901])
    with pytest.raises(ValueError, match="needs 0 scratch"):
        gf.plan_fold_load(**{**kwargs, "prefix_pages": 4}, scratch_block_ids=[900])


# ---------------------------------------------------------------------------
# Spans through the planner against the shared list, then the lane exchange:
# every token where the decode writer reads it.
# ---------------------------------------------------------------------------


def _token_bytes(pos):
    return np.array([pos + 1, (pos * 7 + 3) & 0xFFFFFFFF], dtype="<u4").view(np.uint8)


def _lane_cases():
    cases = []
    for last in range(4):
        for prefix in (0, 1, 2, 3, 5):
            expected = 8 + last
            cases.append((4, expected * 1024 - 7, prefix))
    cases.append((4, 4096, 0))
    cases.append((4, 3 * 4096 + 17, 7))
    for prefix in (0, 3):
        cases.append((2, 3 * 4096 + 17, prefix))
    for prefix in (0, 5, 9):
        cases.append((8, 3 * 4096 + 17, prefix))
    return cases


@pytest.mark.parametrize(("fold", "num_tokens", "prefix_pages"), _lane_cases())
def test_lane_wire_spans_registration_and_exchange_reproduce_the_decode_writer(
    fold, num_tokens, prefix_pages
):
    width = 8  # bytes a token in this golden
    live = PAGE * width
    dst_dcp = SRC_DCP // fold
    geom = gf.FoldGeometry(fold=fold, page_tokens=PAGE, interleave=INTERLEAVE)
    src_blocks = math.ceil(num_tokens / (PAGE * SRC_DCP))
    rng = np.random.default_rng(1000 * fold + num_tokens + prefix_pages)
    src_table = [int(b) for b in rng.permutation(src_blocks + 5)[:src_blocks]]
    dst_page = PAGE * dst_dcp
    expected = math.ceil(num_tokens / dst_page)
    head, tail = gf.fold_scratch_counts(
        fold=fold,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        prefix_pages=prefix_pages,
        lane_wire=True,
    )
    ids = [int(b) for b in rng.permutation(expected + head + tail + 6)]
    dst_table, scratch = ids[:expected], ids[expected : expected + head + tail]
    num_dst_blocks = max(ids) + 1
    plan = gf.plan_fold_load(
        fold=fold,
        num_tokens=num_tokens,
        dst_page_tokens=dst_page,
        request_block_ids=dst_table,
        prefix_pages=prefix_pages,
        scratch_block_ids=scratch,
        lane_wire=True,
    )

    # Producer pages as its DCP16 writer fills them (filler past the prompt).
    src_pos = _writer_positions(num_tokens, SRC_DCP, src_table)
    src_pages = []
    for r in range(SRC_DCP):
        pages = np.full((max(src_table) + 1, live), 0xEE, dtype=np.uint8)
        for block in src_table:
            for s in range(PAGE):
                if src_pos[r][block, s] >= 0:
                    pages[block, s * width : (s + 1) * width] = _token_bytes(
                        src_pos[r][block, s]
                    )
        src_pages.append(pages)
    # The decode: its prefix pages as the writer holds them, the rest zero.
    dst_pos = _writer_positions(num_tokens, dst_dcp, dst_table)
    dst_pages = []
    for unit in range(SRC_DCP):
        d = unit % dst_dcp
        pages = np.zeros((num_dst_blocks, live), dtype=np.uint8)
        for block in dst_table[:prefix_pages]:
            for s in range(PAGE):
                if dst_pos[d][block, s] >= 0:
                    pages[block, s * width : (s + 1) * width] = _token_bytes(
                        dst_pos[d][block, s]
                    )
        dst_pages.append(pages)
    prefix_before = [p[dst_table[:prefix_pages]].copy() for p in dst_pages]

    # What every decode rank registers: one block a group, clipped at whole
    # groups (the connector's dst_skip_bytes under the lane wire).
    landing = plan.landing_block_ids
    first_group = plan.wire_skip_pages // fold
    tag_skip = first_group * live
    coverage = [[[] for _ in landing] for _ in range(SRC_DCP)]
    declared = covered = clipped = 0
    for r in range(SRC_DCP):
        registration = lower_glm_dcp_fold_spans(
            tag="mla.nope",
            num_tokens=num_tokens,
            page_tokens=PAGE,
            src_dcp_size=SRC_DCP,
            dst_dcp_size=dst_dcp,
            src_rank=r,
            live_bytes_per_block=live,
            block_ids=src_table,
            dst_shards=SRC_DCP,
            lane_wire=True,
        )
        declared += registration.declared_bytes
        for span in registration.spans:
            assert span.dst_unit_ordinal == r
            clipped += min(max(tag_skip - span.dst_offset_bytes, 0), span.size_bytes)
            src_page = src_pages[r][registration.block_ids[span.src_block_ordinal]]
            for index, in_page, offset, take in _global_span_pieces(
                span, live=live, tag_skip=tag_skip
            ):
                assert index < len(landing), "span past the landing set"
                dst_pages[r][landing[index], in_page : in_page + take] = src_page[
                    offset : offset + take
                ]
                coverage[r][index].append((in_page, in_page + take))
                covered += take
    # One copy of every source page on the wire.
    assert declared == SRC_DCP * src_blocks * live
    assert covered + clipped == declared
    for unit in range(SRC_DCP):
        for index, intervals in enumerate(coverage[unit]):
            assert sorted(intervals) == [(0, live)], f"unit {unit} ordinal {index}"

    landed = [{block: p[block].copy() for block in scratch} for p in dst_pages]
    # The lane program per shard: every lane's slot of every group is read
    # before any target is written, then all g pages are written on every lane.
    for d in range(dst_dcp):
        lanes = [d + dst_dcp * q for q in range(fold)]
        slots = [
            np.stack([dst_pages[u][block] for u in lanes]).reshape(fold, PAGE, width)
            for block in landing
        ]
        for group, slot in zip(plan.groups, slots, strict=True):
            folded = gf.fold_pages_reference(slot, gf.TOKEN_MAJOR, geom)
            folded = folded.reshape(fold, live)
            for u in lanes:
                for h, block in enumerate(group.out):
                    if block != gf.NO_TARGET:
                        dst_pages[u][block] = folded[h]

    for unit in range(SRC_DCP):
        pages = dst_pages[unit]
        np.testing.assert_array_equal(
            pages[dst_table[:prefix_pages]], prefix_before[unit], err_msg="prefix"
        )
        # The head group's scratch holds the lane's landed slot: the lane
        # program reads it and never writes it.
        for block in scratch:
            np.testing.assert_array_equal(pages[block], landed[unit][block])
        d = unit % dst_dcp
        for block in dst_table:
            for s in range(PAGE):
                pos = dst_pos[d][block, s]
                if pos >= 0:
                    np.testing.assert_array_equal(
                        pages[block, s * width : (s + 1) * width],
                        _token_bytes(pos),
                        err_msg=f"unit {unit} block {block} slot {s}",
                    )


# ---------------------------------------------------------------------------
# Lane batches and the step table.
# ---------------------------------------------------------------------------


def test_lane_batches_cut_like_the_fold_and_land_one_block_a_group():
    groups = [
        gf.FoldGroup(land=tuple(range(b, b + 4)), out=tuple(range(b, b + 4)))
        for b in range(100, 100 + 4 * 17, 4)
    ]
    batches = gl.build_lane_fold_batches(4, groups)
    full = gf.build_fold_batches(4, groups)
    assert [b.groups for b in batches] == [b.groups for b in full] == [16, 1]
    assert [b.num_land for b in batches] == [16, 1]
    np.testing.assert_array_equal(batches[0].land, range(100, 164, 4))
    for lane_batch, fold_batch in zip(batches, full, strict=True):
        assert lane_batch.num_writes == fold_batch.num_writes
        np.testing.assert_array_equal(lane_batch.src, fold_batch.src)
        np.testing.assert_array_equal(lane_batch.dst, fold_batch.dst)


def test_lane_table_rows_cut_back_into_each_batch_lists():
    rest = (gf.NO_TARGET,) * 3
    head = gf.FoldGroup(land=(900, *rest), out=(gf.NO_TARGET, 5, 6, 7))
    whole = gf.FoldGroup(land=(8, *rest), out=(8, 9, 10, 11))
    batches = [
        gl.build_lane_fold_batch(4, [head, whole], 4),
        gl.build_lane_fold_batch(4, [whole] * 9, 16),
    ]
    # The lane batches ride in the fold's own step table.
    table = gf.pack_fold_table(4, batches)
    assert table.shape == (gf.FOLD_TABLE_ROWS, gf.fold_row_width(4))
    consts = gl.lane_fold_constants("cpu")
    assert [len(consts.iota[b]) for b in gf.FOLD_GROUP_BUCKETS] == [1, 4, 16]
    for row, batch in zip(table[: len(batches)], batches, strict=True):
        got = gl.lane_fold_row_operands(row, np.arange(batch.groups), 4)
        num_land, land, iota, num_writes, src, dst = got
        assert (num_land[0], num_writes[0]) == (batch.num_land, batch.num_writes)
        np.testing.assert_array_equal(land, batch.land)
        np.testing.assert_array_equal(iota, np.arange(batch.groups))
        np.testing.assert_array_equal(src, batch.src)
        np.testing.assert_array_equal(dst, batch.dst)
    np.testing.assert_array_equal(batches[0].land, [900, 8, 0, 0])
    assert not table[2:].any()
    with pytest.raises(ValueError, match="exceed a table"):
        gf.pack_fold_table(4, batches[:1] * (gf.FOLD_TABLE_ROWS + 1))


# ---------------------------------------------------------------------------
# The connector.
# ---------------------------------------------------------------------------


@pytest.fixture
def lane_env(monkeypatch):
    _unpin_switches(monkeypatch)
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_ADMISSION", "1")
    # On this tree the fold rides on the identity switch (fold_envs).
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "4")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "lane")
    return monkeypatch


def _topology(worker, *, dcp_rank, dst_shards=16):
    with (
        patch(f"{_MOD}._raiden_dst_shards", return_value=dst_shards),
        patch("vllm_torchtpu.distributed.dcp.get_dcp_rank", return_value=dcp_rank),
        patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        patch(f"{_MOD}._check_glm_dcp_fold_scheduler"),
    ):
        return worker._raiden_glm_admission_topology()


def test_lane_wire_switch_follows_the_fold(lane_env):
    from vllm_torchtpu import fold_envs

    assert fold_envs.raiden_glm_dcp_fold_lane_wire()
    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "")
    assert not fold_envs.raiden_glm_dcp_fold_lane_wire()
    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "lane")
    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "0")
    assert not fold_envs.raiden_glm_dcp_fold_lane_wire()


def test_lane_wire_stays_out_of_the_compile_hash(lane_env):
    from vllm_torchtpu.compilation.tpu_compiler import (
        _FOLD_COMPILE_ENV_IGNORED,
        _fold_compile_env_factors,
    )

    assert "TPU_RAIDEN_GLM_DCP_FOLD_WIRE" in _FOLD_COMPILE_ENV_IGNORED
    assert "TPU_RAIDEN_GLM_DCP_FOLD_WIRE" not in _fold_compile_env_factors()


def test_lane_wire_admits_tp16_dcp16_producer_and_tp16_dcp4_decode(lane_env):
    producer = _dcp_worker(is_producer=True, tp_rank=13, dst_dcp=4)
    assert _topology(producer, dcp_rank=13) == "tp16dcp16_fold4_prefill"
    decode = _dcp_worker(is_producer=False, tp_rank=13, dcp=4, dst_dcp=4)
    assert _topology(decode, dcp_rank=1) == "tp16dcp4_fold4_decode"


def test_lane_wire_admission_fails_closed(lane_env):
    producer = _dcp_worker(is_producer=True, tp_rank=13, dst_dcp=4)
    with pytest.raises(ValueError, match="TPU_RAIDEN_DST_SHARDS"):
        _topology(producer, dcp_rank=13, dst_shards=8)
    # A decode at TP16 DCP2 has 8 lanes a shard for the fold's 4 slots.
    decode = _dcp_worker(is_producer=False, tp_rank=13, dcp=2, dst_dcp=2)
    with pytest.raises(ValueError, match="decode_context_parallel_size \\*"):
        _topology(decode, dcp_rank=1)
    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "pair")
    with pytest.raises(ValueError, match="is not one of"):
        _topology(producer, dcp_rank=13)
    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "lane")
    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "0")
    with pytest.raises(ValueError, match="needs TPU_RAIDEN_GLM_DCP_FOLD"):
        _topology(producer, dcp_rank=13)


def test_lane_wire_refuses_the_lane_probe(lane_env):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _glm_dcp_fold_probe_lanes,
    )

    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES", "0,5,10,15")
    decode = _dcp_worker(is_producer=False, tp_rank=1, dcp=4, dst_dcp=4)
    with pytest.raises(ValueError, match="needs every lane"):
        _glm_dcp_fold_probe_lanes(decode.vllm_config, False)


def test_lane_wire_refuses_the_lane_probe_from_the_smoke_settings(lane_env):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _glm_dcp_fold_probe_lanes,
    )

    decode = _dcp_worker(is_producer=False, tp_rank=1, dcp=4, dst_dcp=4)
    extra = decode.vllm_config.kv_transfer_config.kv_connector_extra_config
    extra["glm_dcp_fold_smoke"] = {"probe_lanes": "0,5,10,15"}
    with pytest.raises(ValueError, match="needs every lane"):
        _glm_dcp_fold_probe_lanes(decode.vllm_config, False)


def test_lane_wire_decode_staging_is_one_page_a_group(lane_env):
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    worker = _dcp_worker(is_producer=False, tp_rank=1, dcp=4, dst_dcp=4)
    worker.vllm_config.cache_config.block_size = 256
    worker.vllm_config.model_config.max_model_len = 202_752
    pools = [
        SimpleNamespace(tag=rpm.TAG_MLA_NOPE, storage_index=0, layer_name="l0"),
        SimpleNamespace(tag=rpm.TAG_DSA_IDX, storage_index=1, layer_name="l0i"),
    ]
    with patch.object(worker, "_max_request_blocks", return_value=1):
        hints = worker._raiden_staging_blocks_per_pool(SimpleNamespace(pools=pools), ())
    # ceil(202,752 / 4,096) = 50 pages a decode rank, a quarter of the fold's.
    assert hints == [50, 50]


_TAG_LIVE = {
    "mla.nope": (131072, 512),
    "mla.rope": (32768, 512),
    "dsa.idx": (33792, 528),
}


def _lane_decode(facade, tp_rank=0):
    from .test_tpu_connector import _make_raiden_worker

    worker = _make_raiden_worker(
        is_producer=False, block_size=256, tp_rank=tp_rank, tp_size=16
    )
    worker.vllm_config.parallel_config.decode_context_parallel_size = 4
    worker._raiden_work_unit = MagicMock()
    worker._stage3_row_geometry = dict(_TAG_LIVE)
    worker._stage3_source_facades["prefill-controller.test:27000"] = facade
    return worker


def _lane_load(uuid, plan, page_tokens=1024):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import LoadMeta

    return LoadMeta(
        uuid=uuid,
        source_req_id=f"src-{uuid}",
        local_block_ids=list(plan.landing_block_ids),
        num_tokens=3 * 4096 + 17,
        src_controller_address="prefill-controller.test:27000",
        src_job_name="prefill",
        src_engine_id="producer-engine",
        src_data_replica_idx=0,
        src_parallelism=16,
        skip_tokens=plan.wire_skip_pages * page_tokens,
        fold_groups=tuple((g.land, g.out) for g in plan.groups),
        fold_target_block_ids=plan.target_block_ids,
    )


@pytest.mark.parametrize("synchronous", [False, True])
def test_lane_wire_decode_registers_one_block_a_group_and_clips_whole_groups(
    lane_env, synchronous
):
    """The transfer a decode rank submits: one landing block a group past the
    clip (land[0]), for every tag; each tag clipped at the skipped groups
    times its page bytes; failures report the load's targets."""
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    facade = MagicMock()
    facade.start_transfer.return_value = True
    worker = _lane_decode(facade)
    table = list(range(100, 113))
    # 13 decode pages, 5 held locally: groups 1-3 land; group 1's first page
    # is a prefix page, so it lands in the one scratch block.
    plan = gf.plan_fold_load(
        fold=4,
        num_tokens=3 * 4096 + 17,
        dst_page_tokens=1024,
        request_block_ids=table,
        prefix_pages=5,
        scratch_block_ids=[900],
        lane_wire=True,
    )
    assert plan.wire_skip_pages == 4
    meta = TPUConnectorMetadata()
    meta.reqs_to_load["dst-lane"] = _lane_load(997, plan)
    units = [MagicMock() for _ in range(16)]
    with (
        patch.object(
            worker,
            "_require_stage3_controller",
            return_value=(MagicMock(), "10.0.0.2:28000"),
        ),
        patch.object(worker, "_stage3_source_work_units", return_value=[MagicMock()]),
        patch.object(worker, "_raiden_destination_work_units", return_value=units),
        patch.object(worker, "_raiden_hbm_memory_type", MagicMock(return_value=3)),
    ):
        worker._submit_stage3_loads(meta, MagicMock(), synchronous=synchronous)
        _flush_stage3_submits(worker)
    (call,) = facade.start_transfer.call_args_list
    kwargs = call.kwargs
    tags = list(_TAG_LIVE)
    landing = [900, table[8], table[12]]
    assert kwargs["transfer_pool_tags"] == tags
    assert kwargs["dst_device_block_ids"] == landing * 3
    assert kwargs["dst_block_counts"] == [3, 3, 3]
    # One skipped group: one page of each tag's space.
    assert kwargs["dst_skip_bytes"] == [live for live, _ in _TAG_LIVE.values()]
    if synchronous:
        assert kwargs["dst_units"] == units
    assert worker._load_block_ids["dst-lane"] == list(plan.target_block_ids)
    assert worker._stage3_fold_plans["dst-lane"].first_group == 1
    assert worker._failed_recving == set()


def test_lane_wire_clip_refuses_a_partial_group(lane_env):
    worker = _lane_decode(MagicMock())
    tags = list(_TAG_LIVE)
    skips, logged = worker._stage3_cache_skip_bytes(tags, 8 * 1024)
    assert skips == [2 * live for live, _ in _TAG_LIVE.values()]
    assert logged == sum(skips)
    with pytest.raises(ValueError, match="whole groups"):
        worker._stage3_cache_skip_bytes(tags, 5 * 1024)


class _Event:
    def __init__(self):
        self.fired = False

    def record(self):
        pass

    def query(self):
        return self.fired


def _lane_fold_worker(tp_rank=5):
    worker = _dcp_worker(is_producer=False, tp_rank=tp_rank, dcp=4, dst_dcp=4)
    worker.vllm_config.cache_config.block_size = 256
    worker._stage3_fold_pools = [MagicMock()]
    worker._stage3_fold_forms = [gf.PoolForm(gf.TOKEN_MAJOR, (256, 128), "uint32")]
    worker._stage3_fold_ptrs = [7]
    worker._stage3_fold_consts = gl.lane_fold_constants("cpu")
    worker._stage3_fold_lane_mesh = object()
    return worker


def _plan(req_id, groups, first_group=0):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import _Stage3FoldPlan

    return _Stage3FoldPlan(
        groups=tuple(groups),
        targets=tuple(b for _, out in groups for b in out if b != gf.NO_TARGET),
        check=False,
        source_req_id=f"src-{req_id}",
        num_tokens=4096,
        first_group=first_group,
    )


def _owe(worker, req_id, uuid=5):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _glm_dcp_fold_ready_key,
    )

    key = _glm_dcp_fold_ready_key(uuid, req_id)
    worker._stage3_fold_ready_owed[req_id] = key
    return key


def _named(*req_ids, step=3):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    return TPUConnectorMetadata(fold_list=list(req_ids), fold_step=step)


def test_lane_wire_worker_launches_the_lane_programs_from_one_table(lane_env):
    worker = _lane_fold_worker()
    consts = worker._stage3_fold_consts

    rest = (gf.NO_TARGET,) * 3

    def groups(first, count):
        return [
            ((b, *rest), tuple(range(b, b + 4)))
            for b in range(first, first + 4 * count, 4)
        ]

    head = ((900, *rest), (gf.NO_TARGET, 301, 302, 303))
    # Loads named together: 17 + 3 groups run as lane programs of 16 and 4.
    for req_id, plan_groups in (("a", groups(100, 17)), ("b", [head, *groups(304, 2)])):
        worker._stage3_fold_plans[req_id] = _plan(req_id, plan_groups)
        _owe(worker, req_id)
        worker._done_recving.add(req_id)
    tables = []

    def upload(fold, batches, device):
        tables.append(gf.pack_fold_table(fold, batches))
        return tables[-1]

    program = MagicMock(return_value="m")
    worker._stage3_fold_push_program = program
    fold_program = MagicMock()
    with (
        patch(f"{_MOD}.synchronize_tensors"),
        patch.object(gf, "upload_fold_table", side_effect=upload),
        patch.object(gf, "fold_program", return_value=fold_program),
        patch(f"{_MOD}.torch.tpu.Event", side_effect=_Event, create=True),
        patch(f"{_MOD}._dynamo_graph_count", return_value=0),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
    ):
        worker._stage3_fold_poll(set())
        worker._stage3_fold_take_named(_named("a", "b"))
    fold_program.assert_not_called()
    (table,) = tables
    calls = program.call_args_list
    assert len(calls) == 2
    for call, row, bucket in zip(calls, (0, 1), (16, 4), strict=True):
        _, got_table, got_row, got_iota = call.args
        assert got_table is table
        assert got_row is consts.rows[row] and got_iota is consts.iota[bucket]
    first, last = table[0], table[1]
    assert (first[0], first[1]) == (16, 64)
    np.testing.assert_array_equal(first[2:18], range(100, 164, 4))
    # Load a's last group, then load b's head group (its first target) and
    # two whole groups.
    assert (last[0], last[1]) == (4, 15)
    np.testing.assert_array_equal(last[2:6], [164, 900, 304, 308])
    assert worker._stage3_fold_inflight


def test_lane_wire_failed_rank_folds_and_reports_received_after_its_event(lane_env):
    """A rank whose receive failed keeps its plan, reports ready, folds the
    load when a step names it, and reports it received only after its own
    fold's event (C13, C9, C14)."""
    worker = _lane_fold_worker()
    worker._ensure_raiden_transfer_engine = MagicMock
    worker._poll_finished = lambda engine: None
    worker._submit_stage3_loads = lambda *args, **kwargs: None
    worker._stage3_fold_plans["r"] = _plan(
        "r", [((4, *(gf.NO_TARGET,) * 3), (4, 5, 6, 7))]
    )
    worker._stage3_fold_targets["r"] = (4, 5, 6, 7)
    key = _owe(worker, "r")
    worker._load_block_ids["r"] = [4, 5, 6, 7]
    worker._record_stage3_load_failure("r", [4])
    assert worker.get_block_ids_with_load_errors() == {4, 5, 6, 7}
    events = []

    def new_event(**kwargs):
        del kwargs
        events.append(_Event())
        return events[-1]

    program = MagicMock(return_value="m")
    worker._stage3_fold_push_program = program
    with (
        patch(f"{_MOD}.synchronize_tensors"),
        patch.object(gf, "upload_fold_table", side_effect=lambda f, b, d: ()),
        patch(f"{_MOD}.torch.tpu.Event", side_effect=new_event, create=True),
        patch(f"{_MOD}._dynamo_graph_count", return_value=0),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
    ):
        _, recving = worker.get_finished(set())
        # Ready, not received.
        assert recving == {key}
        assert "r" in worker._stage3_fold_parked and not worker._stage3_fold_ended
        worker._stage3_fold_take_named(_named("r"))
        program.assert_called_once()
        _, recving = worker.get_finished(set())
        assert recving == set()
        events[0].fired = True
        _, recving = worker.get_finished(set())
        assert recving == {"r"}
        _, recving = worker.get_finished(set())
        assert recving == set()


def test_lane_wire_group_count_mismatch_raises(lane_env):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    worker = _lane_fold_worker()
    worker._stage3_fold_parked["r"] = _plan(
        "r", [((4, *(gf.NO_TARGET,) * 3), (4, 5, 6, 7))]
    )
    metadata = TPUConnectorMetadata(fold_list=["r"], fold_step=9, fold_group_counts=[2])
    with pytest.raises(RuntimeError, match="holds 1 groups of load r"):
        worker._stage3_fold_take_named(metadata)


def test_lane_wire_scheduler_names_loads_with_their_group_counts(lane_env):
    from .test_glm_dcp_fold_connector import _fold_decode

    decode = _fold_decode()
    decode._stage3_fold_live_uuids.update(a=1, b=2)
    decode._stage3_fold_group_counts.update(a=3, b=17)
    decode._stage3_fold_names = ["b", "a"]
    meta = decode.build_connector_meta(None)
    assert (meta.fold_list, meta.fold_group_counts) == (["b", "a"], [17, 3])


def test_lane_wire_rejected_bind_keeps_the_plan_and_reports_the_targets(lane_env):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    worker = _lane_decode(MagicMock())
    plan = gf.plan_fold_load(
        fold=4,
        num_tokens=3 * 4096 + 17,
        dst_page_tokens=1024,
        request_block_ids=list(range(100, 113)),
        prefix_pages=5,
        scratch_block_ids=[900],
        lane_wire=True,
    )
    meta = TPUConnectorMetadata()
    meta.reqs_to_load["dst-lane"] = _lane_load(997, plan)
    with (
        patch.object(
            worker,
            "_require_stage3_controller",
            return_value=(MagicMock(), "10.0.0.2:28000"),
        ),
        patch.object(
            worker, "_bind_stage3_request_ids", side_effect=ValueError("bound")
        ),
    ):
        worker._submit_stage3_loads(meta, MagicMock(), synchronous=False)
    assert "dst-lane" in worker._stage3_fold_plans
    assert "dst-lane" in worker._stage3_fold_ready_owed
    assert worker._failed_recving == {"dst-lane"}
    # The landing list is [900, 108, 112]; the failure reports every target.
    assert worker.get_block_ids_with_load_errors() == set(plan.target_block_ids)


def test_lane_wire_staging_failure_reports_the_targets(lane_env):
    from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
        TPUConnectorMetadata,
    )

    worker = _lane_decode(MagicMock())
    plan = gf.plan_fold_load(
        fold=4,
        num_tokens=4096 + 17,
        dst_page_tokens=1024,
        request_block_ids=list(range(100, 105)),
        prefix_pages=1,
        scratch_block_ids=[900],
        lane_wire=True,
    )
    # Two groups, the first landing in scratch.
    assert plan.landing_block_ids == (900, 104)
    meta = TPUConnectorMetadata()
    meta.reqs_to_load["dst-lane"] = _lane_load(998, plan)
    with (
        patch.object(
            worker,
            "_require_stage3_controller",
            return_value=(MagicMock(), "10.0.0.2:28000"),
        ),
        patch.object(
            worker, "_stage3_source_work_units", side_effect=ValueError("no source")
        ),
    ):
        worker._submit_stage3_loads(meta, MagicMock(), synchronous=False)
    assert worker._failed_recving == {"dst-lane"}
    assert worker.get_block_ids_with_load_errors() == {101, 102, 103, 104}


def test_lane_wire_producer_advertises_its_wire_form(lane_env):
    from vllm.v1.request import RequestStatus

    from .test_tpu_connector import _make_raiden_scheduler

    producer = _make_raiden_scheduler(is_producer=True, block_size=256, tp_size=16)
    parallel = producer.vllm_config.parallel_config
    parallel.decode_context_parallel_size = 16
    parallel.cp_kv_cache_interleave_size = 4
    producer.vllm_config.kv_transfer_config.kv_connector_extra_config = {
        "destination_decode_context_parallel_size": 4,
        "destination_cp_kv_cache_interleave_size": 4,
    }
    req = SimpleNamespace(
        request_id="fold",
        num_prompt_tokens=10_000,
        num_computed_tokens=10_000,
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        kv_transfer_params=None,
    )
    with (
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_CONTROLLER_ADDRESS", "p:27000"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_ENGINE_ID", "producer"),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 16),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None),
        patch(f"{_MOD}._raiden_dst_shards", return_value=16),
    ):
        _, params = producer.request_finished(req, [100, 101, 102])
    assert (params["src_dcp_fold"], params["src_dcp_fold_wire"]) == (4, "lane")


@pytest.mark.parametrize(
    ("decode_wire", "producer_wire", "accepted"),
    [
        ("lane", "lane", True),
        ("lane", None, False),
        ("lane", "", False),
        ("", "lane", False),
        ("", "", True),
        ("", None, True),
    ],
)
def test_fold_decode_refuses_a_peer_on_the_other_wire_form(
    lane_env, decode_wire, producer_wire, accepted
):
    from .test_glm_dcp_identity import _load_params
    from .test_tpu_connector import _make_raiden_scheduler

    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", decode_wire)
    decode = _make_raiden_scheduler(is_producer=False, tp_size=16)
    parallel = decode.vllm_config.parallel_config
    parallel.decode_context_parallel_size = 4
    parallel.cp_kv_cache_interleave_size = 4
    request = SimpleNamespace(request_id="dst-req", num_prompt_tokens=10_000)
    params = _load_params(
        dst_dcp_size=4, src_dcp_size=16, src_dcp_fold=4, src_dcp_fold_wire=producer_wire
    )
    error = decode._validate_load_params(request, params)
    assert (error is None) == accepted, error
    if not accepted:
        assert "TPU_RAIDEN_GLM_DCP_FOLD_WIRE" in error


def test_lane_wire_byte_check_runs_on_every_rank_and_skips_a_failed_load(lane_env):
    checked = {}
    for tp_rank, failed in ((13, False), (13, True), (2, False)):
        worker = _lane_fold_worker(tp_rank)
        plan = _plan("r", [((4, *(gf.NO_TARGET,) * 3), (4, 5, 6, 7))])
        worker._stage3_fold_queue["r"] = dataclasses.replace(plan, check=True)
        if failed:
            worker._failed_recving.add("r")
        worker._stage3_fold_push_program = MagicMock(return_value="m")
        with (
            patch(f"{_MOD}.synchronize_tensors"),
            patch.object(gf, "upload_fold_table", side_effect=lambda f, b, d: ()),
            patch.object(gf, "chunk_digests", return_value=["d"]) as digests,
            patch(f"{_MOD}.torch.tpu.Event", side_effect=_Event, create=True),
            patch(f"{_MOD}._dynamo_graph_count", return_value=0),
            patch(
                "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
                return_value=7,
            ),
        ):
            worker._stage3_fold_dispatch(_named("r"), 0)
        checked[(tp_rank, failed)] = digests.call_count
    assert checked == {(13, False): 1, (13, True): 0, (2, False): 1}


def test_lane_wire_watchdog_ends_the_process_after_30_s(lane_env, caplog):
    import logging

    worker = _lane_fold_worker()
    exits = []
    with (
        patch("os._exit", side_effect=exits.append),
        patch("faulthandler.dump_traceback") as stacks,
    ):
        worker._stage3_fold_watchdog_check(100.0)
        worker._stage3_fold_inflight.append(
            SimpleNamespace(step=41, req_ids=["a", "b"], dispatched_at=100.0)
        )
        worker._stage3_fold_publish_watch()
        worker._stage3_fold_watchdog_check(129.0)
        assert not exits
        with caplog.at_level(logging.ERROR):
            worker._stage3_fold_watchdog_check(130.5)
        assert exits == [1] and stacks.call_count == 1
        assert '"glm_dcp_fold_lane_hang"' in caplog.text and '"step": 41' in caplog.text
        worker._stage3_fold_inflight.clear()
        worker._stage3_fold_publish_watch()
        assert worker._stage3_fold_watch is None


def _warm_worker(lane_env, reserved):
    worker = _lane_fold_worker()
    worker._stage3_fold_pools[0].device = "cpu"
    worker._stage3_fold_lane_mesh = None
    worker._stage3_fold_consts = None
    stats = iter({"reserved": r, "allocated": 90, "limit": 100} for r in reserved)
    return worker, stats


@pytest.mark.parametrize(
    ("reserved", "raises"), [((2000, 2000), False), ((2000, 2001), True)]
)
def test_lane_wire_programs_compile_after_warm_up_without_raising_the_reserve(
    lane_env, reserved, raises
):
    worker, stats = _warm_worker(lane_env, reserved)
    mesh = object()

    def setup(geom):
        worker._stage3_fold_lane_mesh = mesh

    with (
        patch(f"{_MOD}.synchronize_tensors") as sync,
        patch(
            "vllm_torchtpu.worker.hbm_account.allocator_stats",
            side_effect=lambda: next(stats),
        ),
        patch.object(worker, "_stage3_fold_lane_setup", side_effect=setup),
        patch.object(gp, "push_fold_step_program", return_value="p") as build,
        patch.object(gp, "precompile_push_folds", return_value=["m"] * 3) as compile_,
        patch.object(worker, "_stage3_fold_start_watchdog") as watchdog,
        patch(f"{_MOD}._dynamo_graph_count", return_value=12),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
    ):
        if raises:
            with pytest.raises(RuntimeError, match="raised the program reserve"):
                worker.glm_dcp_fold_after_warm_up()
            watchdog.assert_not_called()
        else:
            worker.glm_dcp_fold_after_warm_up()
            watchdog.assert_called_once()
    assert sync.call_args_list[0].kwargs == {"wait": True}
    assert build.call_args.args[2] is mesh
    assert build.call_args.args[3] == worker.tp_rank
    assert compile_.call_args.args[0] == "p"
    assert worker._stage3_fold_push_program == "p"
    assert worker._stage3_fold_stats["graphs_at_setup"] == 12
    assert worker._stage3_fold_consts.iota[4].tolist() == [0, 1, 2, 3]


def test_lane_wire_setup_compiles_no_fold_program(lane_env):
    worker = _lane_fold_worker()
    worker.named_kv_caches = {}
    with patch.object(gf, "precompile_folds") as precompile:
        worker._stage3_fold_setup()
    precompile.assert_not_called()


def test_after_warm_up_is_a_no_op_off_the_lane_wire(lane_env):
    lane_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "")
    worker = _lane_fold_worker()
    with patch.object(gp, "precompile_push_folds") as compile_:
        worker.glm_dcp_fold_after_warm_up()
    compile_.assert_not_called()


def test_worker_runs_the_connector_hook_after_capture(lane_env):
    from vllm_torchtpu.worker import tpu_worker

    calls = []
    connector = SimpleNamespace(after_warm_up=lambda: calls.append("hook"))
    self = MagicMock()
    self.model_runner.capture_model.side_effect = lambda: calls.append("capture")
    with (
        patch.object(tpu_worker, "has_kv_transfer_group", return_value=True),
        patch.object(tpu_worker, "get_kv_transfer_group", return_value=connector),
        patch.object(tpu_worker, "set_torch_threads_for_runtime"),
        patch.object(tpu_worker, "freeze_gc_heap"),
        patch.object(tpu_worker, "maybe_attach_gc_debug_callback"),
    ):
        tpu_worker.TPUWorker.compile_or_warm_up_model(self)
    assert calls == ["capture", "hook"]


def _glm_pools(blocks=3):
    """One layer's latent, rotary and SEQ_ALONG_LANE indexer pools at the
    served fp8 shapes, and a second layer's pair."""
    import torch

    def pair():
        return (
            torch.zeros((blocks, 256, 128), dtype=torch.int32),
            torch.zeros((blocks, 32, 128), dtype=torch.int32),
        )

    return {
        "model.layers.0.self_attn.attn": pair(),
        "model.layers.0.self_attn.indexer.k_cache": torch.zeros(
            (blocks, 33, 4, 256), dtype=torch.uint8
        ),
        "model.layers.1.self_attn.attn": pair(),
    }


def test_byte_check_digests_every_pool_and_each_role(lane_env, caplog):
    import base64
    import json
    import logging

    import torch

    worker = _lane_fold_worker()
    worker.named_kv_caches = _glm_pools()
    worker._stage3_fold_setup()
    assert worker._stage3_fold_roles == [
        "latent",
        "rotary",
        "index",
        "latent",
        "rotary",
    ]
    assert [f.kind for f in worker._stage3_fold_forms] == [
        gf.TOKEN_MAJOR,
        gf.TOKEN_MAJOR,
        gf.TOKEN_MINOR,
        gf.TOKEN_MAJOR,
        gf.TOKEN_MAJOR,
    ]
    seen = {}

    def digests(pools, forms, geom, block_ids):
        seen[len(seen)] = [tuple(p.shape) for p in pools]
        return [torch.full((gf.DIGEST_BLOCKS, 64), len(seen), dtype=torch.int64)]

    geom = gf.FoldGeometry(fold=4, page_tokens=256, interleave=4)
    with patch.object(gf, "chunk_digests", side_effect=digests):
        tensors = worker._stage3_fold_chunk_digests(geom, [1, 2])
    assert list(tensors) == ["all", "latent", "rotary", "index"]
    assert seen[1] == [(3, 256, 128)] * 2
    assert seen[2] == [(3, 32, 128)] * 2
    assert seen[3] == [(3, 33, 4, 256)]
    with caplog.at_level(logging.INFO):
        worker._stage3_fold_log_digests("dst", "src-r", [0, 1], tensors, 4096)
    messages = [r.getMessage() for r in caplog.records]
    record = json.loads(next(m for m in messages if "glm_dcp_fold_digest" in m))
    assert record["role_pools"] == {"latent": 2, "rotary": 2, "index": 1}
    rows = {
        role: np.frombuffer(base64.b64decode(text), "<u4").reshape(2, 64)
        for role, text in record["role_digests"].items()
    }
    assert {role: int(r[0, 0]) for role, r in rows.items()} == {
        "latent": 2,
        "rotary": 3,
        "index": 4,
    }
    assert record["digests"]


def test_fold_setup_refuses_a_cache_entry_that_is_not_a_pair(lane_env):
    import torch

    worker = _lane_fold_worker()
    worker.named_kv_caches = {"l0": (torch.zeros((2, 256, 128), dtype=torch.int32),)}
    with pytest.raises(ValueError, match="cache pairs"):
        worker._stage3_fold_setup()
