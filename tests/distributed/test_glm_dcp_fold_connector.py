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
"""GLM DCP fold in the Raiden connector (TPU_RAIDEN_GLM_DCP_FOLD).

Admission, the producer's send metadata, the decode's per-request check, the
scratch reserve and its deferral, the load plan the scheduler emits, and the
worker's queue -> dispatch -> event -> report order. No TPU runtime.
"""

import dataclasses
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from vllm.v1.request import RequestStatus

from vllm_torchtpu import envs, fold_envs
from vllm_torchtpu.distributed.kv_transfer.raiden import glm_dcp_fold as gf

from .test_glm_dcp_identity import _dcp_worker, _load_params
from .test_tpu_connector import _MOD, _make_raiden_scheduler


def _unpin_switches(monkeypatch):
    """Makes every switch of envs and fold_envs read the environment again."""
    # Both modules compute a switch in their module __getattr__. A
    # monkeypatch.setattr on one restores it at undo as a plain module
    # attribute, which shadows os.environ for the rest of the process; drop
    # those entries here, and monkeypatch puts them back at teardown.
    for mod in (envs, fold_envs):
        for name in mod.environment_variables:
            monkeypatch.delitem(vars(mod), name, raising=False)


@pytest.fixture
def fold_env(monkeypatch):
    _unpin_switches(monkeypatch)
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_ADMISSION", "1")
    # On this tree the fold rides on the identity switch (fold_envs).
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "1")
    monkeypatch.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "4")
    return monkeypatch


def _topology(worker, *, dcp_rank, dst_shards=16):
    with (
        patch(f"{_MOD}._raiden_dst_shards", return_value=dst_shards),
        patch("vllm_torchtpu.distributed.dcp.get_dcp_rank", return_value=dcp_rank),
        patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
        patch(f"{_MOD}._check_glm_dcp_fold_scheduler"),
    ):
        return worker._raiden_glm_admission_topology()


# ---------------------------------------------------------------------------
# Admission.
# ---------------------------------------------------------------------------


def test_fold_admits_dcp16_producer_and_dcp4_decode(fold_env):
    producer = _dcp_worker(is_producer=True, tp_rank=13, dst_dcp=4)
    assert _topology(producer, dcp_rank=13) == "tp16dcp16_fold4_prefill"
    decode = _dcp_worker(is_producer=False, tp_rank=13, dcp=4, dst_dcp=4)
    assert _topology(decode, dcp_rank=1) == "tp16dcp4_fold4_decode"


@pytest.mark.parametrize(
    ("worker_kwargs", "topology_kwargs", "message"),
    [
        # The destination must run the producer's DCP divided by the fold.
        (dict(dst_dcp=8), {}, "divided by the fold"),
        (dict(dst_dcp=16), {}, "divided by the fold"),
        (dict(dst_interleave=8), {}, "same interleave"),
        # TP == DCP on the producer: no producer lanes.
        (
            dict(tp_size=16, dcp=8, dst_dcp=2),
            dict(dcp_rank=5),
            "tensor_parallel_size ==",
        ),
    ],
)
def test_fold_producer_topology_fails_closed(
    fold_env, worker_kwargs, topology_kwargs, message
):
    kwargs = dict(is_producer=True, tp_rank=5, dst_dcp=4)
    kwargs.update(worker_kwargs)
    with pytest.raises(ValueError, match=message):
        _topology(_dcp_worker(**kwargs), **{"dcp_rank": 5, **topology_kwargs})


def test_fold_needs_the_identity_switch(fold_env):
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "0")
    for worker, dcp_rank in (
        (_dcp_worker(is_producer=True, dst_dcp=4), 3),
        (_dcp_worker(is_producer=False, tp_rank=1, dcp=4, dst_dcp=4), 1),
    ):
        with pytest.raises(ValueError, match="needs TPU_RAIDEN_GLM_DCP_IDENTITY=1"):
            _topology(worker, dcp_rank=dcp_rank)


def test_the_fold_takes_the_identity_transfers_place(fold_env):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    assert tc._raiden_glm_dcp_fold() == 4
    assert not tc._raiden_glm_dcp_identity()
    assert tc._raiden_glm_dcp_whole_pages()
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "0")
    assert tc._raiden_glm_dcp_identity()


def test_fold_decode_keeps_the_indexer_pool_along_the_lane(fold_env):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
    from vllm_torchtpu.kernels.deepseek_v4.streamindex_topk import (
        KVLayout,
        get_kv_cache_shape,
        indexer_kv_layout,
    )

    fold_env.delenv("VLLM_TPU_INDEXER_KV_CACHE_MODE", raising=False)
    decode = _dcp_worker(is_producer=False, tp_rank=13, dcp=4, dst_dcp=4)
    # The served page (--block-size 256); SEQ_ALONG_LANE needs a multiple of 128.
    page = 256
    decode.vllm_config.cache_config.block_size = page
    assert indexer_kv_layout(page) == KVLayout.SEQ_ALONG_LANE
    assert tc._glm_indexer_seq_along_lane(decode.vllm_config)
    # The pool the fold re-deals: [P, 33, 4, page] u8, tokens on the lane.
    shape = get_kv_cache_shape(8, page, 128, KVLayout.SEQ_ALONG_LANE)
    assert shape[-1] == page
    assert gf.page_kind(shape, page, seq_along_lane=True) == gf.TOKEN_MINOR
    # Without the identity switch the indexer pool falls back to
    # HEAD_ALONG_SUBLANE, which is why the connector refuses such a fold.
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "0")
    assert indexer_kv_layout(page) == KVLayout.HEAD_ALONG_SUBLANE


def test_fold_decode_refuses_inline_loads(fold_env):
    decode = _dcp_worker(is_producer=False, tp_rank=1, dcp=4, dst_dcp=4)
    with (
        patch(f"{_MOD}._raiden_dst_shards", return_value=16),
        patch("vllm_torchtpu.distributed.dcp.get_dcp_rank", return_value=1),
        patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=True),
        patch(f"{_MOD}._check_glm_dcp_fold_scheduler"),
        pytest.raises(ValueError, match="inline Raiden loads"),
    ):
        decode._raiden_glm_admission_topology()


def test_whole_page_switches_follow_the_fold(fold_env):
    from vllm_torchtpu import fold_envs

    assert fold_envs.raiden_glm_dcp_fold() == 4
    assert fold_envs.raiden_glm_dcp_whole_pages()
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD", "0")
    assert fold_envs.raiden_glm_dcp_fold() == 0
    assert fold_envs.raiden_glm_dcp_whole_pages()
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_IDENTITY", "0")
    assert not fold_envs.raiden_glm_dcp_whole_pages()


# ---------------------------------------------------------------------------
# Producer metadata and the decode's check.
# ---------------------------------------------------------------------------


def test_fold_producer_publishes_its_dcp_and_the_fold(fold_env):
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
        # 9999 tokens at DCP16: three 4096-token producer scheduler blocks.
        delay, params = producer.request_finished(req, [100, 101, 102])
    assert delay
    assert (params["dst_tp_size"], params["dst_dcp_size"]) == (16, 4)
    assert (params["src_dcp_size"], params["src_dcp_fold"]) == (16, 4)
    assert producer.reqs_to_send["fold"].local_block_ids == [100, 101, 102]


@pytest.mark.parametrize(
    ("overrides", "accepted"),
    [
        (dict(dst_dcp_size=4, src_dcp_size=16, src_dcp_fold=4), True),
        # An identity producer (no fold) at DCP4, or a DCP16 one without it.
        (dict(dst_dcp_size=4, src_dcp_size=4), False),
        (dict(dst_dcp_size=4, src_dcp_size=16), False),
        (dict(dst_dcp_size=4, src_dcp_size=8, src_dcp_fold=2), False),
        (
            dict(
                dst_dcp_size=4, src_dcp_size=16, src_dcp_fold=4, src_interleave_size=8
            ),
            False,
        ),
    ],
)
def test_fold_decode_checks_the_producer(fold_env, overrides, accepted):
    decode = _make_raiden_scheduler(is_producer=False, tp_size=16)
    parallel = decode.vllm_config.parallel_config
    parallel.decode_context_parallel_size = 4
    parallel.cp_kv_cache_interleave_size = 4
    request = SimpleNamespace(request_id="dst-req", num_prompt_tokens=10_000)
    error = decode._validate_load_params(request, _load_params(**overrides))
    assert (error is None) == accepted, error


# ---------------------------------------------------------------------------
# Scratch reserve, deferral and the load plan.
# ---------------------------------------------------------------------------


def _reserve_config(inflight):
    cfg = MagicMock()
    cfg.kv_transfer_config.kv_connector = "TPURaidenConnector"
    cfg.kv_transfer_config.is_kv_consumer = True
    cfg.kv_transfer_config.is_kv_producer = False
    cfg.scheduler_config.max_num_inflight_kv_loads = inflight
    return cfg


def test_scheduler_reserve_takes_the_top_blocks(fold_env):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        glm_dcp_fold_scheduler_reserve,
    )

    kv = dataclasses.make_dataclass(
        "KV", ["num_blocks", "kv_cache_tensors", "kv_cache_groups"]
    )(3308, [], [])
    cfg = _reserve_config(3)
    # Without the lane wire a load holds up to 2 * (fold - 1) scratch blocks.
    scheduler_kv, reserved = glm_dcp_fold_scheduler_reserve(cfg, kv)
    assert scheduler_kv.num_blocks == 3290 and kv.num_blocks == 3308
    assert reserved == tuple(range(3290, 3308))
    cfg.kv_transfer_config.is_kv_consumer = False
    cfg.kv_transfer_config.is_kv_producer = True
    assert glm_dcp_fold_scheduler_reserve(cfg, kv) == (kv, ())


def test_scheduler_reserve_needs_the_inflight_cap(fold_env):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        glm_dcp_fold_scheduler_reserve,
    )

    kv = SimpleNamespace(num_blocks=3308)
    with pytest.raises(ValueError, match="max-num-inflight-kv-loads"):
        glm_dcp_fold_scheduler_reserve(_reserve_config(None), kv)
    with pytest.raises(ValueError, match="must leave"):
        glm_dcp_fold_scheduler_reserve(_reserve_config(600), kv)


def _fold_decode(prefix_aware=True):
    with (
        patch(f"{_MOD}.tpu_envs.TPU_KV_RESHARD_TRANSPORT", "raiden", create=True),
        patch(
            f"{_MOD}.tpu_envs.TPU_RAIDEN_PREFIX_AWARE_LOAD", prefix_aware, create=True
        ),
        patch(f"{_MOD}._prefix_aware_load_supported", return_value=True),
    ):
        decode = _make_raiden_scheduler(
            is_producer=False, block_size=256, tp_size=16, enable_prefix_caching=True
        )
    parallel = decode.vllm_config.parallel_config
    parallel.decode_context_parallel_size = 4
    parallel.cp_kv_cache_interleave_size = 4
    # The decode's arena: one lease of a max-length (1,048,576-token) load.
    decode._stage3_fold_staging_slots = 1024
    return decode


def _fold_request(req_id, num_tokens):
    request = MagicMock()
    request.request_id = req_id
    request.num_prompt_tokens = num_tokens + 1
    request.num_computed_tokens = 0
    request.prompt_token_ids = [0] * (num_tokens + 1)
    request.kv_transfer_params = _load_params(
        req_id=f"src-{req_id}",
        num_tokens=num_tokens,
        dst_dcp_size=4,
        src_dcp_size=16,
        src_dcp_fold=4,
    )
    return request


def _patched_scheduler_calls():
    return (
        patch(f"{_MOD}.tpu_envs.TPU_KV_RESHARD_TRANSPORT", "raiden", create=True),
        patch(f"{_MOD}.dist_utils.get_raiden_inline_load", return_value=False),
    )


def test_partial_head_and_tail_load_leases_scratch_and_frees_it_on_the_aggregate(
    fold_env,
):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    # 9 destination pages (8,999 tokens at 1,024 a page), 2 held locally:
    # groups 0..2, head scratch 2, tail scratch 3.
    request = _fold_request("r1", 8 * 1024 + 807)
    table = list(range(50, 59))
    blocks = MagicMock()
    blocks.get_block_ids.return_value = (table,)
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        matched, is_async = decode.get_num_new_matched_tokens(request, 2 * 1024)
        assert (matched, is_async) == (6 * 1024 + 807, True)
        assert decode._stage3_fold_scratch_wanted == {"r1": 5}
        decode.update_state_after_alloc(request, blocks, matched)
    load = decode.reqs_to_load["r1"]
    assert load.skip_tokens == 0  # whole-group clip: prefix 2 < one group
    assert load.fold_target_block_ids == tuple(table[2:])
    assert len(load.local_block_ids) == 12
    scratch = set(load.local_block_ids) - set(table)
    assert len(scratch) == 5 and scratch <= set(range(900, 924))
    assert not set(load.local_block_ids) & set(table[:2])
    assert len(load.fold_groups) == 3
    assert set(decode._stage3_fold_scratch_held["r1"]) == scratch
    assert len(decode._stage3_fold_scratch_free) == 19
    decode.build_connector_meta(None)
    assert decode._stage3_fold_scratch_wanted == {}
    decode.update_connector_output(
        SimpleNamespace(finished_sending=None, finished_recving={"r1"})
    )
    assert len(decode._stage3_fold_scratch_free) == 24
    assert "r1" not in decode._stage3_fold_scratch_held


def test_load_waits_when_the_reserve_cannot_cover_it(fold_env):
    decode = _fold_decode()
    decode.bind_fold_scratch([900, 901])
    request = _fold_request("r2", 8 * 1024 + 807)  # needs 2 + 3
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        assert decode.get_num_new_matched_tokens(request, 2 * 1024) == (None, False)
        assert decode._stage3_fold_deferrals == 1
        # A whole-group load needs no scratch and goes ahead.
        whole = _fold_request("r3", 8 * 1024)
        assert decode.get_num_new_matched_tokens(whole, 4 * 1024) == (4 * 1024, True)


def test_load_logs_its_scratch_wait_from_the_first_deferral(fold_env, caplog):
    import logging

    decode = _fold_decode()
    decode.bind_fold_scratch([900, 901])
    request = _fold_request("r4", 8 * 1024 + 807)  # needs 2 + 3
    table = list(range(50, 59))
    blocks = MagicMock()
    blocks.get_block_ids.return_value = (table,)
    t1, t2 = _patched_scheduler_calls()
    clock = [100.0]
    with (
        t1,
        t2,
        patch(f"{_MOD}.time.monotonic", side_effect=lambda: clock[0]),
        caplog.at_level(logging.INFO),
    ):
        for now in (100.0, 100.5):
            clock[0] = now
            assert decode.get_num_new_matched_tokens(request, 2 * 1024) == (
                None,
                False,
            )
            decode.build_connector_meta(None)
        assert decode._stage3_fold_deferred["r4"] == (100.0, 2)
        decode.bind_fold_scratch(list(range(900, 924)))
        clock[0] = 102.25
        matched, _ = decode.get_num_new_matched_tokens(request, 2 * 1024)
        decode.update_state_after_alloc(request, blocks, matched)
    assert not decode._stage3_fold_deferred
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if "Stage-3 fold load req_id=r4 " in r.getMessage()
    ]
    assert "scratch_wait_ms=2250.0 scratch_deferred_passes=2 " in line
    # A request that finishes while it waits drops its entry.
    other = _fold_request("r5", 8 * 1024 + 807)
    decode.bind_fold_scratch([900])
    with t1, t2:
        assert decode.get_num_new_matched_tokens(other, 2 * 1024) == (None, False)
        assert "r5" in decode._stage3_fold_deferred
        other.status = RequestStatus.FINISHED_ABORTED
        decode.request_finished(other, [])
    assert "r5" not in decode._stage3_fold_deferred


def test_reservation_is_per_pass_and_dropped_on_finish(fold_env):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 906)))
    a, b = _fold_request("a", 5 * 1024 + 1), _fold_request("b", 5 * 1024 + 1)
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        # Each needs 1 head + 2 tail = 3; two fit, a third would not.
        assert decode.get_num_new_matched_tokens(a, 1024)[1]
        assert decode.get_num_new_matched_tokens(b, 1024)[1]
        c = _fold_request("c", 5 * 1024 + 1)
        assert decode.get_num_new_matched_tokens(c, 1024) == (None, False)
        # Asking again replaces a request's own reservation.
        assert decode.get_num_new_matched_tokens(a, 1024)[1]
        assert decode._stage3_fold_scratch_wanted == {"a": 3, "b": 3}
    decode.build_connector_meta(None)
    assert decode._stage3_fold_scratch_wanted == {}


def test_no_reserve_bound_fails_loudly(fold_env):
    decode = _fold_decode()
    t1, t2 = _patched_scheduler_calls()
    with t1, t2, pytest.raises(RuntimeError, match="GlmDcpFold"):
        decode.get_num_new_matched_tokens(_fold_request("r", 5000), 1024)


# ---------------------------------------------------------------------------
# Worker: park and report ready at the poll, fold when a step names the load,
# report received after the event.
# ---------------------------------------------------------------------------


class _Event:
    def __init__(self):
        self.fired = False

    def record(self):
        pass

    def query(self):
        return self.fired


def _fold_worker():
    worker = _dcp_worker(is_producer=False, tp_rank=1, dcp=4, dst_dcp=4)
    worker.vllm_config.cache_config.block_size = 256
    pool = MagicMock()
    worker._stage3_fold_pools = [pool]
    worker._stage3_fold_forms = [gf.PoolForm(gf.TOKEN_MAJOR, (256, 128), "uint32")]
    worker._stage3_fold_ptrs = [7]
    worker._stage3_fold_consts = gf.fold_constants(4, "cpu")
    return worker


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


def _plan(req_id, groups, first_group=0, check=False):
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import _Stage3FoldPlan

    return _Stage3FoldPlan(
        groups=tuple(groups),
        targets=tuple(b for _, out in groups for b in out if b != gf.NO_TARGET),
        check=check,
        source_req_id=f"src-{req_id}",
        num_tokens=4096,
        first_group=first_group,
    )


def test_worker_reports_a_folded_load_only_after_its_event(fold_env):
    worker = _fold_worker()
    groups = [((4, 5, 6, 7), (4, 5, 6, 7))]
    worker._stage3_fold_plans["r"] = _plan("r", groups)
    key = _owe(worker, "r")
    events = []

    def new_event(**kwargs):
        del kwargs
        events.append(_Event())
        return events[-1]

    worker._done_recving.add("r")
    program = MagicMock(return_value="m")
    with (
        patch(f"{_MOD}.synchronize_tensors"),
        patch.object(
            gf,
            "upload_fold_table",
            side_effect=lambda fold, batches, device: list(batches),
        ) as upload,
        patch.object(gf, "fold_program", return_value=program),
        patch(f"{_MOD}.torch.tpu.Event", side_effect=new_event, create=True),
        patch(f"{_MOD}._dynamo_graph_count", return_value=0),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
    ):
        worker._stage3_fold_poll(set())
        assert "r" not in worker._done_recving and "r" in worker._stage3_fold_parked
        assert worker._stage3_fold_ready_out == {key}
        assert not worker._stage3_fold_ready_owed
        program.assert_not_called()
        worker._stage3_fold_take_named(_named("r"))
        program.assert_called_once()
        assert not worker._stage3_fold_parked
        (batch,) = [b for call in upload.call_args_list for b in call.args[1]]
        assert (batch.num_land, batch.num_writes) == (4, 4)
        worker._stage3_fold_poll(set())
        assert "r" not in worker._done_recving  # event not fired
        events[0].fired = True
        worker._stage3_fold_poll(set())
        assert "r" in worker._done_recving
        assert not worker._stage3_fold_inflight


@pytest.mark.parametrize(("table_rows", "uploads"), [(16, 1), (1, 2)])
def test_worker_uploads_one_table_a_step_and_gives_each_program_its_row(
    fold_env, monkeypatch, caplog, table_rows, uploads
):
    import json
    import logging

    # The constants are cached with FOLD_TABLE_ROWS rows; take them first.
    worker = _fold_worker()
    consts = worker._stage3_fold_consts
    monkeypatch.setattr(gf, "FOLD_TABLE_ROWS", table_rows)

    def groups(first, count):
        return [
            (tuple(range(b, b + 4)), tuple(range(b, b + 4)))
            for b in range(first, first + 4 * count, 4)
        ]

    # Loads named together: 17 + 3 groups run as programs of 16 and 4.
    for req_id, first, count in (("a", 100, 17), ("b", 300, 3)):
        worker._stage3_fold_plans[req_id] = _plan(req_id, groups(first, count))
        _owe(worker, req_id)
        worker._done_recving.add(req_id)
    tables = []

    def upload(fold, batches, device):
        tables.append(gf.pack_fold_table(fold, batches))
        return tables[-1]

    program = MagicMock(return_value="m")
    with (
        patch(f"{_MOD}.synchronize_tensors"),
        patch.object(gf, "upload_fold_table", side_effect=upload),
        patch.object(gf, "fold_program", return_value=program),
        patch(f"{_MOD}.torch.tpu.Event", side_effect=_Event, create=True),
        patch(f"{_MOD}._dynamo_graph_count", return_value=0),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
        caplog.at_level(logging.INFO),
    ):
        worker._stage3_fold_poll(set())
        worker._stage3_fold_take_named(_named("a", "b"))
    assert len(tables) == uploads
    calls = program.call_args_list
    assert len(calls) == 2
    rows = [0, 1] if uploads == 1 else [0, 0]
    for call, row, bucket, table in zip(
        calls, rows, (16, 4), (tables[0], tables[-1]), strict=True
    ):
        _, got_table, got_row, got_iota = call.args
        assert got_table is table
        assert got_row is consts.rows[row] and got_iota is consts.iota[bucket]
    # The table's rows carry the batches' lists in list order: load a's 16
    # groups, then its last group and load b's 3.
    first = tables[0][rows[0]]
    assert first[0] == 64 and first[1] == 64
    np.testing.assert_array_equal(first[2:6], [100, 101, 102, 103])
    last = tables[-1][rows[1]]
    assert last[0] == 16 and last[1] == 16
    np.testing.assert_array_equal(last[2:18], [164, 165, 166, 167, *range(300, 312)])
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if '"glm_dcp_fold_step"' in r.getMessage()
    ]
    record = json.loads(line)
    assert (record["programs"], record["uploads"], record["groups"]) == (2, uploads, 20)


def test_worker_logs_a_slow_dispatch_by_phase_with_its_compiles(fold_env, caplog):
    import json
    import logging

    worker = _fold_worker()
    worker._stage3_fold_plans["r"] = _plan("r", [((4, 5, 6, 7), (4, 5, 6, 7))])
    _owe(worker, "r")
    worker._done_recving.add("r")
    ticks = iter(float(i) for i in range(100))
    graphs = iter([3, 4, 4, 4])
    with (
        patch(f"{_MOD}.synchronize_tensors"),
        patch.object(
            gf, "upload_fold_table", side_effect=lambda fold, batches, device: ()
        ),
        patch.object(gf, "fold_program", return_value=MagicMock(return_value="m")),
        patch(f"{_MOD}.torch.tpu.Event", side_effect=_Event, create=True),
        patch(f"{_MOD}._dynamo_graph_count", side_effect=lambda: next(graphs)),
        patch(f"{_MOD}.time.perf_counter", side_effect=lambda: next(ticks)),
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=7,
        ),
        caplog.at_level(logging.INFO),
    ):
        worker._stage3_fold_poll(set())
        worker._stage3_fold_take_named(_named("r"))
    stats = worker._stage3_fold_stats
    assert stats["slow_dispatches"] == 1 and stats["dispatch_compiles"] == 1
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if '"glm_dcp_fold_slow_dispatch"' in r.getMessage()
    ]
    record = json.loads(line)
    # Each phase spans one tick of the fake clock (1 s).
    assert record["phases_ms"]["launch"] == 1000.0
    assert record["compiles"] == 1 and record["programs"] == 1
    assert set(record["phases_ms"]) == {
        "ptr_before",
        "flush",
        "upload",
        "launch",
        "digest",
        "event",
    }


def test_worker_skips_the_fold_of_an_aborted_landed_load(fold_env):
    worker = _fold_worker()
    worker._stage3_fold_plans["r"] = _plan("r", [((4, 5, 6, 7), (4, 5, 6, 7))])
    key = _owe(worker, "r")
    worker._done_recving.add("r")
    worker._stage3_fold_poll({"r"})
    # Landed and aborted together: ready and received, never parked.
    assert "r" in worker._done_recving and not worker._stage3_fold_parked
    assert worker._stage3_fold_ready_out == {key}
    # Parked, then aborted before any step named it.
    worker._stage3_fold_plans["q"] = _plan("q", [((4, 5, 6, 7), (4, 5, 6, 7))])
    _owe(worker, "q")
    worker._done_recving = {"q"}
    worker._stage3_fold_poll(set())
    assert "q" in worker._stage3_fold_parked and "q" not in worker._done_recving
    worker._stage3_fold_poll({"q"})
    assert "q" in worker._done_recving and not worker._stage3_fold_parked


def test_worker_reports_a_failed_load_ready_and_ignores_its_name(fold_env):
    worker = _fold_worker()
    worker._stage3_fold_plans["r"] = _plan("r", [((4, 5, 6, 7), (4, 5, 6, 7))])
    key = _owe(worker, "r")
    worker._failed_recving.add("r")
    worker._stage3_fold_poll(set())
    assert worker._stage3_fold_ready_out == {key}
    assert worker._stage3_fold_ended == {"r"} and not worker._stage3_fold_plans
    program = MagicMock()
    with patch.object(gf, "fold_program", return_value=program):
        worker._stage3_fold_take_named(_named("r"))
    program.assert_not_called()
    assert not worker._stage3_fold_ended


def test_worker_moved_pool_fails_loudly(fold_env):
    worker = _fold_worker()
    with (
        patch(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest._storage_ptr",
            return_value=8,
        ),
        pytest.raises(RuntimeError, match="moved pool 0"),
    ):
        worker._stage3_fold_check_ptrs("after")


def test_fold_decode_staging_covers_whole_groups(fold_env):
    worker = _dcp_worker(is_producer=False, tp_rank=1, dcp=4, dst_dcp=4)
    worker.vllm_config.cache_config.block_size = 256
    worker.vllm_config.model_config.max_model_len = 202_752
    from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm

    pools = [
        SimpleNamespace(tag=rpm.TAG_MLA_NOPE, storage_index=0, layer_name="l0"),
        SimpleNamespace(tag=rpm.TAG_DSA_IDX, storage_index=1, layer_name="l0i"),
    ]
    with patch.object(worker, "_max_request_blocks", return_value=1):
        hints = worker._raiden_staging_blocks_per_pool(SimpleNamespace(pools=pools), ())
    # 4 * ceil(202,752 / 4,096) = 200 pages a decode rank.
    assert hints == [200, 200]


def test_fold_decode_refuses_a_scheduler_without_the_reserve(fold_env):
    from vllm_torchtpu.core.glm_dcp_fold_scheduler import (
        GlmDcpFoldAsyncScheduler,
        GlmDcpFoldScheduler,
    )
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _check_glm_dcp_fold_scheduler,
    )

    cfg = MagicMock()
    for cls in (GlmDcpFoldAsyncScheduler, GlmDcpFoldScheduler):
        cfg.scheduler_config.get_scheduler_cls.return_value = cls
        _check_glm_dcp_fold_scheduler(cfg)
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    cfg.scheduler_config.get_scheduler_cls.return_value = AsyncScheduler
    with pytest.raises(ValueError, match="GlmDcpFold"):
        _check_glm_dcp_fold_scheduler(cfg)


def test_fold_plan_refuses_a_block_of_a_live_load_or_the_reserve(fold_env):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    t1, t2 = _patched_scheduler_calls()
    blocks = MagicMock()
    with t1, t2:
        first = _fold_request("first", 4 * 1024)
        blocks.get_block_ids.return_value = ([50, 51, 52, 53],)
        decode.get_num_new_matched_tokens(first, 0)
        decode.update_state_after_alloc(first, blocks, 4 * 1024)
        # A second load handed a block the first still lands into.
        second = _fold_request("second", 4 * 1024)
        blocks.get_block_ids.return_value = ([53, 60, 61, 62],)
        decode.get_num_new_matched_tokens(second, 0)
        with pytest.raises(AssertionError):
            decode.update_state_after_alloc(second, blocks, 4 * 1024)
        # A block from the reserve.
        third = _fold_request("third", 4 * 1024)
        blocks.get_block_ids.return_value = ([70, 71, 72, 905],)
        decode.get_num_new_matched_tokens(third, 0)
        with pytest.raises(AssertionError):
            decode.update_state_after_alloc(third, blocks, 4 * 1024)
    decode.update_connector_output(
        SimpleNamespace(finished_sending=None, finished_recving={"first"})
    )
    assert "first" not in decode._stage3_fold_live_targets


@pytest.mark.parametrize("mk_engine", [False, True])
def test_fold_load_off_the_null_block(fold_env, mk_engine):
    """With TPU_MK_ENGINE a folded load refuses a target page on block 0, the
    pools' zero page the decode megakernel reads, before it leases scratch;
    without it the load is planned as before."""
    fold_env.setenv("TPU_MK_ENGINE", "1" if mk_engine else "0")
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    t1, t2 = _patched_scheduler_calls()
    blocks = MagicMock()
    with t1, t2:
        real = _fold_request("on-real-pages", 4 * 1024)
        blocks.get_block_ids.return_value = ([50, 51, 52, 53],)
        decode.get_num_new_matched_tokens(real, 0)
        decode.update_state_after_alloc(real, blocks, 4 * 1024)
        assert decode.reqs_to_load["on-real-pages"].fold_target_block_ids == (
            50,
            51,
            52,
            53,
        )
        null = _fold_request("on-the-null-block", 4 * 1024)
        blocks.get_block_ids.return_value = ([60, 61, 0, 62],)
        decode.get_num_new_matched_tokens(null, 0)
        if mk_engine:
            with pytest.raises(
                AssertionError, match="the prefill-to-decode fill writes block 0"
            ):
                decode.update_state_after_alloc(null, blocks, 4 * 1024)
            assert "on-the-null-block" not in decode.reqs_to_load
            assert "on-the-null-block" not in decode._stage3_fold_scratch_held
        else:
            decode.update_state_after_alloc(null, blocks, 4 * 1024)
            load = decode.reqs_to_load["on-the-null-block"]
            assert load.fold_target_block_ids == (60, 61, 0, 62)


# ---------------------------------------------------------------------------
# Lane probe (TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES): one rank a shard lands.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lanes", ["0,1,2,3", "0,5,10,15"])
def test_probe_lanes_name_the_destination_units_in_shard_order(fold_env, lanes):
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES", lanes)
    decode = _dcp_worker(is_producer=False, tp_rank=6, dcp=4, dst_dcp=4)
    want = tuple(int(x) for x in lanes.split(","))
    assert decode._stage3_probe_lanes == want
    with (
        patch.object(decode, "_new_raiden_id", side_effect=lambda fields: fields),
        patch.object(decode, "_raiden_work_unit_fields", side_effect=lambda r: r),
    ):
        assert decode._raiden_destination_work_units() == list(want)


@pytest.mark.parametrize("lanes", ["1,2,3,0", "0,4,8,12", "0,1,2", "0,1,2,19"])
def test_probe_lanes_fail_closed_at_admission(fold_env, lanes):
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES", lanes)
    decode = _dcp_worker(is_producer=False, tp_rank=6, dcp=4, dst_dcp=4)
    with pytest.raises(ValueError, match="one TP rank a DCP shard"):
        _topology(decode, dcp_rank=2)


def test_probe_skipping_rank_reports_an_accepted_load_without_folding(fold_env):
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES", "0,1,2,3")
    worker = _dcp_worker(is_producer=False, tp_rank=6, dcp=4, dst_dcp=4)
    worker._bind_stage3_request_ids("r", "src-r")
    worker._stage3_tp_submits.add("r")
    worker._stage3_inflight_submits.add("r")
    worker._stage3_fold_plans["r"] = _plan("r", [((4, 5, 6, 7), (4, 5, 6, 7))])
    key = _owe(worker, "r")
    group = MagicMock()
    group.broadcast_object.return_value = {"r": "accepted"}
    with patch(f"{_MOD}.get_tp_group", return_value=group):
        worker._sync_stage3_tp_submit_states()
    # Ready on acceptance; received once a step names it, without a fold.
    assert worker._stage3_fold_probe_wait == {"r"}
    assert worker._stage3_fold_ready_out == {key}
    assert "r" not in worker._stage3_fold_plans
    program = MagicMock()
    with patch.object(gf, "fold_program", return_value=program):
        worker._stage3_fold_take_named(_named("r"))
    program.assert_not_called()
    assert "r" in worker._done_recving and "r" in worker._stage3_terminal_loads
    assert not worker._stage3_fold_probe_wait


def test_probe_landing_rank_waits_for_its_native_terminal(fold_env):
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_PROBE_LANES", "0,5,10,15")
    worker = _dcp_worker(is_producer=False, tp_rank=5, dcp=4, dst_dcp=4)
    worker._stage3_tp_submits.add("r")
    worker._stage3_inflight_submits.add("r")
    worker._stage3_fold_plans["r"] = _plan("r", [((4, 5, 6, 7), (4, 5, 6, 7))])
    _owe(worker, "r")
    group = MagicMock()
    group.broadcast_object.return_value = {"r": "accepted"}
    with patch(f"{_MOD}.get_tp_group", return_value=group):
        worker._sync_stage3_tp_submit_states()
    assert not worker._stage3_fold_probe_wait and "r" in worker._stage3_fold_plans
    assert "r" in worker._stage3_fold_ready_owed


# ---------------------------------------------------------------------------
# Staging admission in deferral order, and the release of a finished load.
# ---------------------------------------------------------------------------


def _alloc(decode, request, table, num_computed):
    blocks = MagicMock()
    blocks.get_block_ids.return_value = (table,)
    matched, _ = decode.get_num_new_matched_tokens(request, num_computed)
    decode.update_state_after_alloc(request, blocks, matched)
    return decode.reqs_to_load[request.request_id]


@pytest.mark.parametrize("lane_wire", [False, True], ids=["four", "lane"])
def test_landed_pages_match_the_plan(lane_wire):
    for num_tokens in (4096, 4097, 8 * 1024 + 807, 20 * 1024):
        expected = -(-num_tokens // 1024)
        for prefix in range(expected):
            head, tail = gf.fold_scratch_counts(
                fold=4,
                num_tokens=num_tokens,
                dst_page_tokens=1024,
                prefix_pages=prefix,
                lane_wire=lane_wire,
            )
            plan = gf.plan_fold_load(
                fold=4,
                num_tokens=num_tokens,
                dst_page_tokens=1024,
                request_block_ids=list(range(100, 100 + expected)),
                prefix_pages=prefix,
                scratch_block_ids=list(range(900, 900 + head + tail)),
                lane_wire=lane_wire,
            )
            assert gf.fold_landed_pages(
                fold=4,
                num_tokens=num_tokens,
                dst_page_tokens=1024,
                prefix_pages=prefix,
                lane_wire=lane_wire,
            ) == len(plan.landing_block_ids)


@pytest.mark.parametrize(
    ("wire", "pages", "at_init"),
    [("", 2 * 1024, 2 * 4), ("lane", 2 * 256, 2 * 1)],
    ids=["four", "lane"],
)
def test_staging_arena_is_the_leases_of_what_each_rank_registers(
    fold_env, wire, pages, at_init
):
    from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc

    if wire:
        fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", wire)
    # The pages a decode rank registers with raiden a lease
    # (_raiden_staging_blocks_per_pool's hint), for the pair's decode: DCP 4,
    # 256-token pages, 1,048,576 tokens.
    cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=4),
        cache_config=SimpleNamespace(block_size=256),
        model_config=SimpleNamespace(max_model_len=1 << 20),
    )
    assert 2 * tc._glm_dcp_staging_pages(cfg, is_producer=False) == pages

    def scheduler(leases):
        with (
            patch(f"{_MOD}.tpu_envs.TPU_KV_RESHARD_TRANSPORT", "raiden", create=True),
            patch(
                f"{_MOD}.dist_utils.get_raiden_pool_staging_leases",
                return_value=leases,
            ),
        ):
            return _make_raiden_scheduler(is_producer=False, block_size=256, tp_size=16)

    # The stand-in config: DCP 1 and 64 tokens, one group of 4 pages.
    assert scheduler(2)._stage3_fold_staging_slots == at_init
    # Unbounded staging (no leases) admits by scratch alone.
    assert scheduler(0)._stage3_fold_staging_slots is None


def test_staging_admission_counts_a_load_until_its_received_aggregate(fold_env, caplog):
    import logging

    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_staging_slots = 20
    t1, t2 = _patched_scheduler_calls()
    clock = [100.0]
    with (
        t1,
        t2,
        patch(f"{_MOD}.time.monotonic", side_effect=lambda: clock[0]),
        caplog.at_level(logging.INFO),
    ):
        # 9 pages, 2 held locally: lands 12 (3 groups of 4).
        r1 = _fold_request("r1", 8 * 1024 + 807)
        load = _alloc(decode, r1, list(range(50, 59)), 2 * 1024)
        assert decode._stage3_fold_staging_held == {"r1": 12}
        assert len(load.local_block_ids) == 12
        decode.build_connector_meta(None)
        # A second such load does not fit beside it: deferred, no allocation.
        r2 = _fold_request("r2", 8 * 1024 + 807)
        assert decode.get_num_new_matched_tokens(r2, 2 * 1024) == (None, False)
        assert decode._stage3_fold_staging_deferrals == 1
        assert decode._stage3_fold_staging_deferred == {"r2": (100.0, 1, 1)}
        # One group would fit in the 8 slots left, but r2 was deferred first.
        r3 = _fold_request("r3", 4 * 1024)
        assert decode.get_num_new_matched_tokens(r3, 0) == (None, False)
        assert decode._stage3_fold_staging_order_deferrals == 1
        assert list(decode._stage3_fold_staging_deferred) == ["r2", "r3"]
        decode.build_connector_meta(None)
        # r1 received (or failed) on every rank: its slots come back.
        decode.update_connector_output(
            SimpleNamespace(finished_sending=None, finished_recving={"r1"})
        )
        assert decode._stage3_fold_staging_held == {}
        clock[0] = 101.5
        _alloc(decode, r2, list(range(70, 79)), 2 * 1024)
        _alloc(decode, r3, list(range(60, 64)), 0)
    assert decode._stage3_fold_staging_held == {"r2": 12, "r3": 4}
    assert not decode._stage3_fold_staging_deferred
    assert list(decode._stage3_fold_staging_waits) == [1500.0, 1500.0]
    (line,) = [
        r.getMessage()
        for r in caplog.records
        if "Stage-3 fold load req_id=r2 " in r.getMessage()
    ]
    assert "staging_wait_ms=1500.0 staging_deferred_passes=1 " in line


def test_lane_wire_staging_counts_one_slot_a_group(fold_env):
    fold_env.setenv("TPU_RAIDEN_GLM_DCP_FOLD_WIRE", "lane")
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_staging_slots = 5

    def request(req_id, num_tokens):
        r = _fold_request(req_id, num_tokens)
        r.kv_transfer_params["src_dcp_fold_wire"] = "lane"
        return r

    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        # 9 pages, 2 held locally: 3 groups, one landing block each.
        r1 = request("r1", 8 * 1024 + 807)
        load = _alloc(decode, r1, list(range(50, 59)), 2 * 1024)
        assert len(load.local_block_ids) == 3
        assert decode._stage3_fold_staging_held == {"r1": 3}
        decode.build_connector_meta(None)
        r2 = request("r2", 8 * 1024 + 807)
        assert decode.get_num_new_matched_tokens(r2, 2 * 1024) == (None, False)
        decode.build_connector_meta(None)
        decode.update_connector_output(
            SimpleNamespace(finished_sending=None, finished_recving={"r1"})
        )
        _alloc(decode, r2, list(range(70, 79)), 2 * 1024)
    assert decode._stage3_fold_staging_held == {"r2": 3}


def test_a_stream_of_small_loads_cannot_pass_a_waiting_large_one(fold_env):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_staging_slots = 16
    next_block = [100]

    def table(pages):
        start = next_block[0]
        next_block[0] += pages
        return list(range(start, start + pages))

    def alloc(request, pages, computed):
        blocks = MagicMock()
        blocks.get_block_ids.return_value = (table(pages),)
        matched, _ = decode.get_num_new_matched_tokens(request, computed)
        if matched is None:
            return False
        decode.update_state_after_alloc(request, blocks, matched)
        return True

    emitted = []
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        # Three one-group loads hold 12 of the 16 slots.
        for i in range(3):
            assert alloc(_fold_request(f"s{i}", 4 * 1024), 4, 0)
            emitted.append(f"s{i}")
        decode.build_connector_meta(None)
        # A 12-slot load waits, and a 4-slot load arrives every pass while the
        # oldest load in flight is received: each would fit in what is free.
        waiting = [(_fold_request("big", 8 * 1024 + 807), 9, 2 * 1024)]
        for step in range(8):
            waiting.append((_fold_request(f"n{step}", 4 * 1024), 4, 0))
            still = []
            for request, pages, computed in waiting:
                if alloc(request, pages, computed):
                    emitted.append(request.request_id)
                else:
                    still.append((request, pages, computed))
            waiting = still
            decode.build_connector_meta(None)
            oldest = next(iter(decode._stage3_fold_staging_held))
            decode.update_connector_output(
                SimpleNamespace(finished_sending=None, finished_recving={oldest})
            )
    # The large load goes once two of the first three have been received, and
    # the small ones follow it in arrival order.
    assert emitted[:4] == ["s0", "s1", "s2", "big"]
    assert emitted[4:] == [f"n{i}" for i in range(len(emitted) - 4)]
    assert len(emitted) > 6
    assert decode._stage3_fold_staging_order_deferrals > 0


def test_a_staging_deferral_that_stops_asking_holds_no_one(fold_env):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_staging_slots = 16
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        for i in range(3):
            _alloc(
                decode,
                _fold_request(f"s{i}", 4 * 1024),
                list(range(10 * i, 10 * i + 4)),
                0,
            )
        decode.build_connector_meta(None)
        big = _fold_request("big", 8 * 1024 + 807)
        assert decode.get_num_new_matched_tokens(big, 2 * 1024) == (None, False)
        decode.build_connector_meta(None)
        # Still asked last pass: it holds a later load.
        late = _fold_request("late", 4 * 1024)
        assert decode.get_num_new_matched_tokens(late, 0) == (None, False)
        decode.build_connector_meta(None)
        # big asked in neither this pass nor the last: late goes, big keeps
        # its place.
        _alloc(decode, late, list(range(40, 44)), 0)
        assert list(decode._stage3_fold_staging_deferred) == ["big"]
        # A request that asks for no fold load gives its place up.
        big.kv_transfer_params["_remote_kv_processed"] = True
        assert decode.get_num_new_matched_tokens(big, 2 * 1024) == (0, False)
        assert not decode._stage3_fold_staging_deferred
        # One silent for the stale bound is dropped by the next ask.
        other = _fold_request("other", 8 * 1024 + 807)
        assert decode.get_num_new_matched_tokens(other, 2 * 1024) == (None, False)
        decode._stage3_fold_meta_step += 1001
        assert decode.get_num_new_matched_tokens(
            _fold_request("next", 4 * 1024), 0
        ) == (None, False)
    assert list(decode._stage3_fold_staging_deferred) == ["next"]


def test_staging_reservation_is_per_pass_and_dropped_on_finish(fold_env):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_staging_slots = 24
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        a, b = _fold_request("a", 8 * 1024 + 807), _fold_request("b", 8 * 1024 + 807)
        assert decode.get_num_new_matched_tokens(a, 2 * 1024)[1]
        assert decode.get_num_new_matched_tokens(b, 2 * 1024)[1]
        c = _fold_request("c", 8 * 1024 + 807)
        assert decode.get_num_new_matched_tokens(c, 2 * 1024) == (None, False)
        assert decode._stage3_fold_staging_wanted == {"a": 12, "b": 12}
        c.status = RequestStatus.FINISHED_ABORTED
        decode.request_finished(c, [])
    assert "c" not in decode._stage3_fold_staging_deferred
    decode.build_connector_meta(None)
    assert decode._stage3_fold_staging_wanted == {}


@pytest.mark.parametrize(
    "status",
    [
        RequestStatus.FINISHED_ABORTED,
        RequestStatus.FINISHED_LENGTH_CAPPED,
        RequestStatus.FINISHED_STOPPED,
        RequestStatus.FINISHED_ERROR,
    ],
    ids=["abort", "length", "stop", "error"],
)
def test_a_finished_load_frees_scratch_and_staging_at_its_aggregate(
    fold_env, caplog, status
):
    import logging

    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_staging_slots = 1024
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        request = _fold_request("r1", 8 * 1024 + 807)
        _alloc(decode, request, list(range(50, 59)), 2 * 1024)
        decode.build_connector_meta(None)
        request.status = status
        decode.request_finished(request, [])
    assert "r1" in decode._stage3_fold_finished_at
    assert decode._stage3_fold_staging_held == {"r1": 12}
    with caplog.at_level(logging.INFO):
        decode.update_connector_output(
            SimpleNamespace(finished_sending=None, finished_recving={"r1"})
        )
    assert decode._stage3_fold_staging_held == {}
    assert len(decode._stage3_fold_scratch_free) == 24
    assert not decode._stage3_fold_finished_at
    assert any(
        "released after its request finished: req_id=r1 " in r.getMessage()
        for r in caplog.records
    )


def test_a_load_over_the_arena_fails_its_start(fold_env):
    decode = _fold_decode()
    decode.bind_fold_scratch(list(range(900, 924)))
    decode._stage3_fold_staging_slots = 8
    request = _fold_request("r1", 8 * 1024 + 807)  # lands 12
    t1, t2 = _patched_scheduler_calls()
    with t1, t2:
        load = _alloc(decode, request, list(range(50, 59)), 2 * 1024)
    assert load.fail_only
    assert decode._stage3_fold_staging_deferrals == 0
    assert decode._stage3_fold_staging_held == {}
