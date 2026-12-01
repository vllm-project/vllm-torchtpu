# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for DeepSeek-V4.1 PCP Stage-3 Raiden KV-transfer support."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm_torchtpu.distributed.kv_transfer import tpu_connector as mod
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_dsv4_row_spans,
)

pytestmark = pytest.mark.cpu_test

_MOD = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"


def _make_cfg(
    *,
    is_producer: bool = True,
    tp: int = 1,
    dp: int = 1,
    pcp: int = 1,
    dcp: int = 1,
    block_size: int = 16,
):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            is_kv_producer=is_producer,
            is_kv_consumer=not is_producer,
            kv_role="kv_producer" if is_producer else "kv_consumer",
            kv_connector_extra_config={},
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            data_parallel_rank=0,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            pipeline_parallel_size=1,
            cp_kv_cache_interleave_size=1,
            rank=0,
        ),
        cache_config=SimpleNamespace(block_size=block_size),
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        speculative_config=None,
    )


def test_dsv4_admission_topology_admits_pcp_producer_only():
    worker = object.__new__(mod.TPURaidenConnectorWorker)
    worker.vllm_config = _make_cfg(is_producer=True, pcp=8)
    worker.is_producer = True
    worker.tp_size = 1
    assert worker._raiden_dsv4_admission_topology() == "pcp8_prefill"

    # Consumer PCP > 1 must be rejected.
    worker.vllm_config = _make_cfg(is_producer=False, pcp=8)
    worker.is_producer = False
    with pytest.raises(ValueError, match="prefill producer"):
        worker._raiden_dsv4_admission_topology()

    # Producer PCP > 1 with TP > 1 or DP > 1 must be rejected.
    worker.is_producer = True
    worker.vllm_config = _make_cfg(is_producer=True, pcp=8, tp=2)
    worker.tp_size = 2
    with pytest.raises(ValueError, match="tp1/dp1/dcp1"):
        worker._raiden_dsv4_admission_topology()

    worker.vllm_config = _make_cfg(is_producer=True, pcp=8, dp=2)
    worker.tp_size = 1
    with pytest.raises(ValueError, match="tp1/dp1/dcp1"):
        worker._raiden_dsv4_admission_topology()


def test_local_raiden_transfer_rank_uses_pcp_rank_under_dsv4_pcp(monkeypatch):
    worker = object.__new__(mod.TPURaidenConnectorWorker)
    worker.vllm_config = _make_cfg(is_producer=True, pcp=8)
    worker.is_producer = True
    worker.tp_size = 1
    worker.tp_rank = 0

    with (
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=True),
        patch("vllm_torchtpu.distributed.pcp.get_pcp_rank", return_value=5),
    ):
        assert worker._local_raiden_transfer_rank() == 5


def test_stage3_transfer_parallelism_and_finished_count_under_dsv4_pcp():
    cfg = _make_cfg(is_producer=True, pcp=8, tp=1)
    sched = object.__new__(mod.TPURaidenConnectorScheduler)
    sched.vllm_config = cfg
    sched.is_producer = True

    worker = object.__new__(mod.TPURaidenConnectorWorker)
    worker.vllm_config = cfg
    worker.is_producer = True
    worker.tp_size = 1

    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=True),
    ):
        assert sched.get_finished_count() == 8
        worker._validate_stage3_transfer_parallelism(8)
        with pytest.raises(ValueError, match=r"PCP \* TP size \(8\)"):
            worker._validate_stage3_transfer_parallelism(1)


def test_consumer_validate_load_params_accepts_pcp_src_parallelism():
    sched = object.__new__(mod.TPURaidenConnectorScheduler)
    sched.vllm_config = _make_cfg(is_producer=False, tp=1, dp=8, pcp=1)
    sched.is_producer = False
    sched._stage3_active_source_req_ids = {}

    req = SimpleNamespace(request_id="dst-1", num_prompt_tokens=128)
    params = {
        "req_id": "src-1",
        "uuid": 42,
        "num_tokens": 128,
        "src_controller_address": "10.0.0.1:27000",
        "src_job_name": "prefill",
        "src_engine_id": "prefill_0",
        "src_data_replica_idx": 0,
        "src_parallelism": 8,
    }
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
    ):
        assert sched._validate_load_params(req, params) is None

    sched._stage3_active_source_req_ids.clear()
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 1, create=True),
    ):
        err = sched._validate_load_params(req, params)
        assert err is not None and "TPU_RAIDEN_TRANSFER_PARALLELISM" in err


def test_request_finished_dsv4_pcp_uses_unscaled_blocks_and_pcp_parallelism():
    from collections import OrderedDict

    from vllm.v1.request import RequestStatus

    cfg = _make_cfg(is_producer=True, pcp=8, tp=1, block_size=16)
    sched = object.__new__(mod.TPURaidenConnectorScheduler)
    sched.vllm_config = cfg
    sched.is_producer = True
    sched.block_size = 16
    sched._stage3_transfer_groups = (
        SimpleNamespace(
            cache_group_index=0, page_tokens=16, slot=False, window_tokens=0
        ),
    )
    sched._stage3_mamba_group_indices = ()
    sched._stage3_local_hit_tokens = {}
    sched._stage3_exact_load_reqs = set()
    sched.reqs_to_send = {}
    sched._stage3_finished_sends = OrderedDict()
    sched._raiden_engine_id = lambda: "prefill_0"

    req = SimpleNamespace(
        request_id="req-1",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_computed_tokens=64,
        num_prompt_tokens=65,
        kv_transfer_params={"do_remote_decode": True},
    )
    with (
        patch(f"{_MOD}._use_raiden_stage3_transport", return_value=True),
        patch(f"{_MOD}._use_raiden_dsv4_admission", return_value=True),
        patch(
            f"{_MOD}._resolved_reshard_controller_address", return_value="host:27000"
        ),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_TRANSFER_PARALLELISM", 8, create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_JOB_NAME", "prefill", create=True),
        patch(f"{_MOD}.tpu_envs.TPU_RAIDEN_MAX_TRANSFER_TOKENS", None, create=True),
        patch(f"{_MOD}._raiden_dst_shards", return_value=1),
        patch(f"{_MOD}._raiden_dst_dcp_size", return_value=1),
    ):
        # 64 tokens / 16 page_tokens = 4 unscaled blocks (must NOT divide by pcp=8).
        delay_free, params = sched.request_finished(
            req, [10, 11, 12, 13], group_block_ids=[[10, 11, 12, 13]]
        )
    assert delay_free is True
    assert params["src_parallelism"] == 8
    assert sched.reqs_to_send["req-1"].local_block_ids == [10, 11, 12, 13]


def test_register_stage3_dsv4_filters_empty_span_tags_for_pcp_ranks():
    worker = object.__new__(mod.TPURaidenConnectorWorker)
    worker.vllm_config = _make_cfg(is_producer=True, pcp=8)
    worker.is_producer = True
    worker.tp_size = 1
    worker.tp_rank = 0
    worker._stage3_dsv4_plan = (
        # 1-page CircularBufferSpec: only rank 0 owns a span; rank 3 gets empty spans.
        SimpleNamespace(
            tag="ring",
            plan_position=0,
            page_tokens=16,
            live_bytes_per_block=4096,
            row_bytes=256,
        ),
        # 10-page main KV: rank 3 owns page 3 (1 span).
        SimpleNamespace(
            tag="main",
            plan_position=1,
            page_tokens=16,
            live_bytes_per_block=4096,
            row_bytes=256,
        ),
    )
    worker._stage3_dsv4_group_blocks = lambda req_meta, num_tokens: (
        SimpleNamespace(num_tokens=16, pages=(5,)),
        SimpleNamespace(num_tokens=160, pages=tuple(range(10, 20))),
    )
    worker._stage3_dsv4_debug_enabled = lambda: False
    worker._stage3_registered_sends = {}
    worker._stage3_terminal_sends = {}
    worker._stage3_reported_sends = set()
    worker._stage3_send_outcomes = {}
    worker._stage3_last_sync_ms = 0.0
    worker._raiden_transfer_parallelism = lambda: 8
    worker._local_raiden_transfer_rank = lambda: 3
    worker._raiden_work_unit = "wu-3"
    worker._raiden_controller_address = "10.0.0.1:27000"
    facade = MagicMock()
    worker._require_stage3_controller = lambda: (facade, "10.0.0.1:27000")

    req_meta = SimpleNamespace(
        uuid=7,
        num_tokens=160,
        expiration_time=9999999999,
        local_block_ids=tuple(range(10, 20)),
        group_block_ids=((5,), tuple(range(10, 20))),
    )
    metadata = SimpleNamespace(reqs_to_send={"req-1": req_meta})
    with patch(f"{_MOD}._register_request_blocks_prelowered") as mock_reg:
        worker._register_stage3_request_blocks_dsv4(metadata)

    call_kwargs = mock_reg.call_args.kwargs
    registered_tags = [reg.tag for reg in call_kwargs["pool_spans"]]
    assert registered_tags == ["main"]
    assert len(call_kwargs["pool_spans"][0].spans) == 1


def test_lower_dsv4_row_spans_8way_pcp_partition_exact_coverage():
    # Verify 8-way round-robin striping across main KV, SWA, and ring state
    # covers 100% of destination bytes with zero overlap.
    configs = [
        ("main", 200, 16, 4096, 256, tuple(range(100, 113))),
        ("swa", 128, 64, 16384, 256, (20, 21)),
        ("ring", 16, 16, 4096, 256, (7,)),
    ]
    for tag, num_tokens, page_tokens, live_bytes, row_bytes, blocks in configs:
        intervals: list[tuple[int, int]] = []
        for rank in range(8):
            reg = lower_dsv4_row_spans(
                tag=tag,
                num_tokens=num_tokens,
                transfer_rank=rank,
                parallelism=8,
                page_tokens=page_tokens,
                live_bytes_per_block=live_bytes,
                row_bytes=row_bytes,
                block_ids=blocks,
            )
            for span in reg.spans:
                base = span.dst_block_index * live_bytes + span.dst_offset_bytes
                for k in range(span.count):
                    start = base + k * span.dst_stride_bytes
                    intervals.append((start, start + span.size_bytes))
        intervals.sort()
        cursor = 0
        for start, end in intervals:
            assert start == cursor, f"{tag}: gap/overlap at {cursor} vs {start}"
            cursor = end
        assert cursor == num_tokens * row_bytes
