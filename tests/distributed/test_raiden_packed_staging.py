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
"""CPU unit tests for model-agnostic Stage-3 Raiden packed staging."""

from __future__ import annotations

import json
import logging
import threading
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from tests.distributed.raiden_test_utils import (
    minimax_m3_named_kv_caches,
    minimax_m3_vllm_config,
)
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import SendMeta
from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging as ps
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PACKED_STAGE3_CHUNK_MAX,
    PackedStage3StagingController,
    pack_blocks_chunked,
    packed_staging_hbm_reserve_bytes,
    packed_staging_hbm_reserve_from_leaves,
    parse_packed_staging_rows,
    stage3_slice_plan,
    take_disjoint_pair,
    unpack_blocks_chunked,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    TAG_MM3_DRAFT_PACKED,
    TAG_MM3_PACKED,
    build_minimax_m3_pool_manifest,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnectorMetadata,
    TPURaidenConnectorWorker,
    _Stage3LoadMeta,
    _Stage3PendingSubmit,
    pd_staging_hbm_reserve_bytes,
    pd_staging_rows,
)
from vllm_torchtpu.offload.raiden_staging import StagingRows


def _make_cpu_jax_programs(layout):
    import jax.numpy as jnp

    from vllm_torchtpu.offload.raiden_staging import make_pack_fn, make_unpack_fn

    pack_fn = make_pack_fn(layout)
    unpack_fn = make_unpack_fn(layout)

    def _to_jnp(t: torch.Tensor):
        if t.dtype == torch.float8_e4m3fn:
            return jnp.asarray(t.view(torch.uint8).numpy()).view(jnp.float8_e4m3fn)
        return jnp.asarray(t.numpy())

    def _copy_from_jnp(dst: torch.Tensor, arr) -> None:
        if dst.dtype == torch.float8_e4m3fn:
            raw = np.asarray(arr.view(jnp.uint8))
            dst.copy_(torch.from_numpy(raw.copy()).view(torch.float8_e4m3fn))
        else:
            dst.copy_(torch.from_numpy(np.asarray(arr).copy()))

    def run_pack(staging, pools, blocks, rows):
        new_staging = pack_fn(
            _to_jnp(staging),
            [_to_jnp(p) for p in pools],
            _to_jnp(blocks),
            _to_jnp(rows),
        )
        _copy_from_jnp(staging, new_staging)
        return rows[0]

    def run_unpack(pools, staging, rows, blocks):
        new_pools = unpack_fn(
            [_to_jnp(p) for p in pools],
            _to_jnp(staging),
            _to_jnp(rows),
            _to_jnp(blocks),
        )
        for pool, new_pool in zip(pools, new_pools, strict=True):
            _copy_from_jnp(pool, new_pool)
        return blocks[0]

    return run_pack, run_unpack


class TestPackedStagingConfigAndReserve:
    @pytest.mark.parametrize(
        ("extra", "expected"),
        [
            ({}, 0),
            ({"packed_staging_rows": None}, 0),
            ({"packed_staging_rows": ""}, 0),
            ({"packed_staging_rows": 0}, 0),
            ({"packed_staging_rows": 1024}, 1024),
            ({"packed_staging_rows": "512"}, 512),
        ],
    )
    def test_parse_packed_staging_rows_valid(self, extra, expected):
        assert parse_packed_staging_rows(extra) == expected

    @pytest.mark.parametrize("bad", [-1, True, False, 1.5, "12.5", "abc"])
    def test_parse_packed_staging_rows_rejects_invalid(self, bad):
        with pytest.raises(ValueError, match="packed_staging_rows"):
            parse_packed_staging_rows({"packed_staging_rows": bad})

    def test_packed_hbm_reserve_matches_staging_allocation(self):
        from vllm_torchtpu.offload.raiden_staging import layout_from_tensors

        caches = minimax_m3_named_kv_caches(
            num_blocks=8,
            num_layers=4,
            num_draft_layers=2,
            int4=True,
            shared_scales=2,
        )
        raw_manifest = build_minimax_m3_pool_manifest(
            named_kv_caches=caches, raw_tensors=(), block_size_tokens=128
        )
        raw_pools = [
            raw_manifest.storages[pool.storage_index] for pool in raw_manifest.pools
        ]
        real_layout = layout_from_tensors(raw_pools, num_blocks=8, rows=16)
        allocated_bytes = real_layout.rows * real_layout.row_bytes
        leaf_specs = {
            name: SimpleNamespace(
                page_size_bytes=(tensor.numel() * tensor.element_size()) // 8
            )
            for name, tensor in caches.items()
        }
        grouped_spec = {"group0": SimpleNamespace(kv_cache_specs=leaf_specs)}

        vllm_cfg_off = minimax_m3_vllm_config(is_producer=True, packed_staging_rows=0)
        assert pd_staging_rows(vllm_cfg_off) == 0
        assert packed_staging_hbm_reserve_bytes(0, grouped_spec) == 0
        assert pd_staging_hbm_reserve_bytes(vllm_cfg_off, grouped_spec) == 0

        vllm_cfg_on = minimax_m3_vllm_config(is_producer=True, packed_staging_rows=16)
        assert pd_staging_rows(vllm_cfg_on) == 16
        assert packed_staging_hbm_reserve_from_leaves(16, leaf_specs) == allocated_bytes
        assert packed_staging_hbm_reserve_bytes(16, grouped_spec) == allocated_bytes
        assert (
            pd_staging_hbm_reserve_bytes(vllm_cfg_on, grouped_spec) == allocated_bytes
        )


class TestPackedChunkedPackUnpack:
    def test_chunked_helpers_split_and_validate_duplicates(self):
        fake_staging = MagicMock()
        pack_blocks_chunked(fake_staging, [0, 1, 2], [3, 4, 5], chunk_max=2)
        assert fake_staging.pack.call_count == 2
        unpack_blocks_chunked(fake_staging, [3, 4, 5], [0, 1, 2], chunk_max=2)
        assert fake_staging.unpack.call_count == 2

        with pytest.raises(ValueError, match="distinct target rows"):
            pack_blocks_chunked(fake_staging, [0, 1], [3, 3], chunk_max=2)
        with pytest.raises(ValueError, match="distinct destination blocks"):
            unpack_blocks_chunked(fake_staging, [3, 4], [0, 0], chunk_max=2)

    def test_chunked_pack_unpack_roundtrip_and_bounded_precompile(self):
        from vllm_torchtpu.offload.raiden_staging import StagingBuffer

        src_caches = minimax_m3_named_kv_caches(
            num_blocks=16, num_layers=2, num_draft_layers=1
        )
        dst_caches = minimax_m3_named_kv_caches(
            num_blocks=20, num_layers=2, num_draft_layers=1
        )
        rng = np.random.default_rng(1234)
        for tensor in src_caches.values():
            if tensor.dtype == torch.uint8:
                tensor.copy_(
                    torch.from_numpy(
                        rng.integers(0, 255, size=tensor.shape, dtype=np.uint8)
                    )
                )
            elif tensor.dtype == torch.float32:
                tensor.copy_(
                    torch.from_numpy(
                        rng.standard_normal(tensor.shape).astype(np.float32)
                    )
                )
            elif tensor.dtype == torch.float8_e4m3fn:
                raw = rng.integers(0, 120, size=tensor.shape, dtype=np.uint8)
                tensor.copy_(torch.from_numpy(raw).view(torch.float8_e4m3fn))

        raw_src = build_minimax_m3_pool_manifest(
            named_kv_caches=src_caches, raw_tensors=(), block_size_tokens=128
        )
        raw_dst = build_minimax_m3_pool_manifest(
            named_kv_caches=dst_caches, raw_tensors=(), block_size_tokens=128
        )
        src_pools = [raw_src.storages[p.storage_index] for p in raw_src.pools]
        dst_pools = [raw_dst.storages[p.storage_index] for p in raw_dst.pools]

        seen_pack_lens: list[int] = []

        def _tracking_programs(layout):
            rp, ru = _make_cpu_jax_programs(layout)

            def _rp(staging, pools, blocks, rows):
                seen_pack_lens.append(int(blocks.shape[0]))
                return rp(staging, pools, blocks, rows)

            return _rp, ru

        src_staging = StagingBuffer(
            src_pools,
            num_blocks=16,
            rows=16,
            device=torch.device("cpu"),
            programs=_tracking_programs,
        )
        dst_staging = StagingBuffer(
            dst_pools,
            num_blocks=20,
            rows=12,
            device=torch.device("cpu"),
            programs=_make_cpu_jax_programs,
        )

        # Bounded precompile with max_pairs=8 compiles ONLY bucket 8, never 16,
        # and leaves block 0 bit-exact.
        b0_before = [p[0].clone() for p in src_pools]
        src_staging.precompile(max_pairs=8)
        assert seen_pack_lens == [8]
        for before, pool in zip(b0_before, src_pools, strict=True):
            assert torch.equal(before.view(torch.uint8), pool[0].view(torch.uint8))

        # Pack 10 non-contiguous source blocks into 10 rows using chunk_max=4
        # (3 chunks: 4 + 4 + 2), simulate Stage-3 suffix copy (skip 3 prefix
        # pages -> copy 7 suffix rows into dst_rows), unpack into dst_blocks.
        src_blocks = [15, 2, 11, 0, 9, 4, 14, 7, 1, 13]
        src_rows = [5, 1, 9, 0, 12, 3, 8, 2, 10, 6]
        pack_blocks_chunked(src_staging, src_blocks, src_rows, chunk_max=4)

        skip_pages = 3
        dst_rows = [11, 4, 0, 9, 2, 7, 1]
        dst_blocks = [19, 3, 14, 8, 17, 5, 10]
        for s_row, d_row in zip(src_rows[skip_pages:], dst_rows, strict=True):
            dst_staging.tensor[d_row].copy_(src_staging.tensor[s_row])

        unpack_blocks_chunked(dst_staging, dst_rows, dst_blocks, chunk_max=4)

        for s_pool, d_pool in zip(src_pools, dst_pools, strict=True):
            for s_bid, d_bid in zip(src_blocks[skip_pages:], dst_blocks, strict=True):
                assert torch.equal(
                    s_pool[s_bid].view(torch.uint8), d_pool[d_bid].view(torch.uint8)
                )


class TestPackedStage3Controller:
    def test_controller_is_model_agnostic_end_to_end(self):
        fake_staging = MagicMock(pools=["pool0"])
        ctrl = PackedStage3StagingController(
            tag="generic.packed",
            staging=fake_staging,
            rows=StagingRows(4),
            chunk_max=2,
        )
        events: list[str] = []
        ctrl.sync_staging = lambda: events.append("sync")  # type: ignore[method-assign]
        req_meta = SimpleNamespace(
            uuid=7, local_block_ids=[10, 11, 12], num_tokens=768, expiration_time=9e9
        )
        ctrl.enqueue_sends(
            reqs_to_send={"r1": req_meta},
            page_tokens=128,
            src_dcp_size=2,
            terminal_sends={},
            registered_sends={},
        )
        registered_tags: list[str] = []

        def _register_one(req_id, _meta, _sched, _rows, spans):
            registered_tags.append(spans[0].tag)
            events.append(f"reg:{req_id}")
            return True

        ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=2,
            transfer_rank=0,
            transfer_parallelism=1,
            row_bytes=4096,
            register_one=_register_one,
        )
        assert registered_tags == ["generic.packed"]
        assert events == ["sync", "reg:r1"]
        assert fake_staging.pack.call_count == 2  # 3 blocks split by chunk_max=2
        assert ctrl.rows.num_free == 1
        ctrl.release_send_rows("r1")
        assert ctrl.rows.num_free == 4

    def test_aborted_load_skips_unpack_and_marks_local_retired(self):
        fake_staging = MagicMock(pools=["pool0"])
        ctrl = PackedStage3StagingController(
            tag="generic.packed",
            staging=fake_staging,
            rows=StagingRows(4),
            chunk_max=4,
        )
        ctrl.recv_rows["r_aborted"] = [0, 1]
        ctrl.handle_transfer_outcomes(
            done_recving=["r_aborted"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup={"r_aborted"},
            load_block_ids={"r_aborted": [10, 11]},
        )
        assert fake_staging.unpack.call_count == 0
        assert ctrl.local_retired == {"r_aborted": True}
        assert not ctrl.unpacking

    def test_overlapping_landed_blocks_unpack_sequentially(self, monkeypatch):
        fake_staging = MagicMock(pools=["pool0"])
        ctrl = PackedStage3StagingController(
            tag="generic.packed",
            staging=fake_staging,
            rows=StagingRows(8),
            chunk_max=8,
        )
        monkeypatch.setattr(ps, "synchronize_tensors", lambda _pools, wait=True: None)
        monkeypatch.setattr(ps, "record_fence_event", lambda: "ev1")
        ctrl.recv_rows["r1"] = [0, 1]
        ctrl.recv_rows["r2"] = [2, 3]
        ctrl.handle_transfer_outcomes(
            done_recving=["r1", "r2"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
            load_block_ids={"r1": [10, 11], "r2": [11, 12]},
        )
        assert fake_staging.unpack.call_count == 2
        assert fake_staging.unpack.call_args_list[0].args == ([0, 1], [10, 11])
        assert fake_staging.unpack.call_args_list[1].args == ([2, 3], [11, 12])
        assert ctrl.unpacking == [(["r1", "r2"], "ev1")]
        assert PACKED_STAGE3_CHUNK_MAX == 128


class TestPackedStage3WorkerLifecycle:
    @staticmethod
    def _configure_packed_env(monkeypatch) -> None:
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")

    def test_producer_pack_sync_register_backpressure_and_reclamation(
        self, monkeypatch
    ):
        self._configure_packed_env(monkeypatch)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)
        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=True, packed_staging_rows=4)
        )
        worker.tp_rank = 0
        worker.tp_size = 8
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "unit-0"
        worker._raiden_controller_address = "10.0.0.1:47700"
        fake_facade = MagicMock()
        fake_facade.get_request_block_status = None
        worker._raiden_controller_facade = fake_facade
        worker._raiden_transfer_engine = MagicMock()
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])

        events: list[tuple[str, Any]] = []
        fake_staging = MagicMock()
        fake_staging.pack.side_effect = lambda blocks, rows: events.append(
            ("pack", (list(blocks), list(rows)))
        )
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=fake_staging,
            rows=StagingRows(4),
        )
        worker._stage3_packed = packed
        monkeypatch.setattr(
            packed, "sync_staging", lambda: events.append(("sync", None))
        )
        fake_facade.register_request_blocks.side_effect = lambda **kwargs: (
            events.append(("register", kwargs))
        )

        # Submit req1 (3 pages) + req2 (3 pages) against 4-row capacity:
        # req1 packs -> syncs -> registers; req2 queues until req1 completes.
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req1"] = SendMeta(
            uuid=101,
            local_block_ids=[10, 11, 12],
            num_tokens=1536,
            expiration_time=9e9,
        )
        meta.reqs_to_send["req2"] = SendMeta(
            uuid=102,
            local_block_ids=[20, 21, 22],
            num_tokens=1536,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta)

        assert [e[0] for e in events] == ["pack", "sync", "register"]
        pack_blocks, pack_rows = events[0][1]
        assert pack_blocks == [10, 11, 12]
        assert len(pack_rows) == 3
        reg_kwargs = events[2][1]
        assert reg_kwargs["req_id"] == "req1"
        assert reg_kwargs["block_ids"] == pack_rows
        assert len(reg_kwargs["pool_spans"]) == 1
        assert reg_kwargs["pool_spans"][0].tag == TAG_MM3_PACKED
        assert reg_kwargs["pool_spans"][0].block_ids == tuple(pack_rows)
        assert packed.rows.num_free == 1
        assert list(packed.pending_send_ids) == ["req2"]

        # Complete req1 natively -> its 3 rows return and req2 immediately
        # drains (pack -> sync -> register).
        events.clear()
        worker._raiden_transfer_engine.poll_stats.return_value = (["req1"], [], [])
        worker._poll_finished(worker._raiden_transfer_engine)
        assert "req1" not in packed.send_rows
        assert "req2" in packed.send_rows
        assert packed.rows.num_free == 1
        assert [e[0] for e in events] == ["pack", "sync", "register"]
        assert events[2][1]["req_id"] == "req2"

        # Complete req2 -> all 4 rows free again.
        worker._raiden_transfer_engine.poll_stats.return_value = (["req2"], [], [])
        worker._poll_finished(worker._raiden_transfer_engine)
        assert packed.rows.num_free == 4

        # Cancelled registration immediately returns its rows.
        def _raise_cancelled(**_kwargs):
            raise RuntimeError("Request block registration was cancelled for req3")

        fake_facade.register_request_blocks.side_effect = _raise_cancelled
        meta3 = TPUConnectorMetadata()
        meta3.reqs_to_send["req3"] = SendMeta(
            uuid=103,
            local_block_ids=[30, 31],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta3)
        assert packed.rows.num_free == 4
        assert "req3" in worker._done_sending

        # Unexpected exception mid-batch returns rows for failed and remaining entries.
        def _raise_boom(**_kwargs):
            raise RuntimeError("controller transient error")

        fake_facade.register_request_blocks.side_effect = _raise_boom
        meta4 = TPUConnectorMetadata()
        meta4.reqs_to_send["req4"] = SendMeta(
            uuid=104, local_block_ids=[40, 41], num_tokens=1024, expiration_time=9e9
        )
        meta4.reqs_to_send["req5"] = SendMeta(
            uuid=105, local_block_ids=[50, 51], num_tokens=1024, expiration_time=9e9
        )
        with pytest.raises(RuntimeError, match="controller transient error"):
            worker._register_stage3_request_row_spans(meta4)
        assert packed.rows.num_free == 4

    def test_consumer_skip_unpack_fence_backpressure_abort_and_quarantine(
        self, monkeypatch
    ):
        self._configure_packed_env(monkeypatch)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 1)
        vllm_cfg = minimax_m3_vllm_config(
            is_producer=False, tp_size=1, packed_staging_rows=4
        )
        worker = TPURaidenConnectorWorker(vllm_cfg)
        worker.tp_rank = 0
        worker.tp_size = 1
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "dst-unit-0"
        worker._raiden_controller_address = "10.0.0.2:47700"
        worker._raiden_controller_facade = MagicMock()
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine
        source_facade = MagicMock()
        source_facade.start_transfer.return_value = True
        worker._stage3_source_facades["10.0.0.1:47700"] = source_facade
        monkeypatch.setattr(
            worker, "_stage3_source_work_units", lambda _m: ["src-unit-0"]
        )
        monkeypatch.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
        monkeypatch.setattr(worker, "_stage3_tp_group", lambda: None)

        unpacked_calls: list[tuple[list[int], list[int]]] = []
        enqueued_writes: list[int] = []
        fake_staging = MagicMock()
        fake_staging.pools = ["pool0"]
        fake_staging.unpack.side_effect = lambda rows, blocks: unpacked_calls.append(
            (list(rows), list(blocks))
        )
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=fake_staging,
            rows=StagingRows(4),
        )
        worker._stage3_packed = packed
        monkeypatch.setattr(
            ps,
            "synchronize_tensors",
            lambda pools, wait=True: enqueued_writes.append(len(pools))
            if not wait
            else None,
        )
        retired_flag = {"done": False}
        monkeypatch.setattr(ps, "record_fence_event", lambda: "evt-1")
        monkeypatch.setattr(ps, "event_is_retired", lambda _ev: retired_flag["done"])

        submitted_kwargs: dict[str, dict] = {}

        def _inline_dispatch(pending: _Stage3PendingSubmit, synchronous: bool = False):
            task = worker._stage_stage3_submit_task(pending, synchronous=True)
            assert task is not None
            submitted_kwargs[pending.destination_req_id] = dict(task.call_kwargs)
            worker._stage3_controller_accepted.add(pending.destination_req_id)

        monkeypatch.setattr(worker, "_dispatch_stage3_load_submit", _inline_dispatch)

        def _load_meta(src_id: str, uuid: int, blocks: list[int], skip_tokens: int = 0):
            return _Stage3LoadMeta(
                uuid=uuid,
                source_req_id=src_id,
                local_block_ids=blocks,
                num_tokens=(len(blocks) + (skip_tokens // 512)) * 512,
                src_controller_address="10.0.0.1:47700",
                src_job_name="prefill",
                src_engine_id="prefill-engine",
                src_data_replica_idx=0,
                src_parallelism=1,
                skip_tokens=skip_tokens,
            )

        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["reqA"] = _load_meta(
            "srcA", 201, [50, 51, 52], skip_tokens=1024
        )
        meta.reqs_to_load["reqB"] = _load_meta("srcB", 202, [60, 61, 62], skip_tokens=0)
        meta.reqs_to_load["reqC"] = _load_meta("srcC", 203, [70, 71], skip_tokens=0)
        worker._submit_stage3_loads(meta, engine, synchronous=False)

        assert set(submitted_kwargs) == {"reqA"}
        rows_a = packed.recv_rows["reqA"]
        assert submitted_kwargs["reqA"]["transfer_pool_tags"] == [TAG_MM3_PACKED]
        assert submitted_kwargs["reqA"]["dst_device_block_ids"] == rows_a
        assert submitted_kwargs["reqA"]["dst_skip_bytes"] == [2 * row_bytes]
        assert worker._load_block_ids["reqA"] == [50, 51, 52]
        assert packed.rows.num_free == 1

        release_calls: list[str] = []
        monkeypatch.setattr(
            worker,
            "_stage3_release_producer_registration",
            lambda req_id, _m, synchronous=False: release_calls.append(req_id),
        )
        engine.poll_stats.return_value = ([], ["srcA"], [])
        _, done_recv = worker.get_finished(finished_req_ids={"reqC"})
        assert "reqA" in done_recv
        assert "reqC" in done_recv
        assert release_calls == ["reqC"]
        assert unpacked_calls == [(rows_a, [50, 51, 52])]
        assert enqueued_writes == [1]
        assert "reqB" not in submitted_kwargs
        assert packed.rows.num_free == 1

        # Fence event retires on next step -> reqA rows return & reqB dispatches!
        retired_flag["done"] = True
        engine.poll_stats.return_value = ([], [], [])
        worker.get_finished(finished_req_ids=set())
        assert "reqA" not in packed.recv_rows
        assert "reqB" in submitted_kwargs
        assert packed.rows.num_free == 1

        # reqB hits native failed_recving -> rows ARE safely returned.
        engine.poll_stats.return_value = ([], [], ["srcB"])
        worker.get_finished(finished_req_ids=set())
        assert "reqB" not in packed.recv_rows
        assert packed.rows.num_free == 4

        # reqD hits expired_uncertain timeout -> rows are QUARANTINED (never returned).
        meta_d: Any = TPUConnectorMetadata()
        meta_d.reqs_to_load["reqD"] = _load_meta("srcD", 204, [80, 81], skip_tokens=0)
        worker._submit_stage3_loads(meta_d, engine, synchronous=False)
        assert packed.rows.num_free == 2
        worker._stage3_pending_controller_failures["reqD"] = 0.0
        engine.poll_stats.return_value = ([], [], [])
        worker.get_finished(finished_req_ids=set())
        assert "reqD" not in packed.recv_rows
        assert packed.rows.num_free == 2  # quarantined, NOT 4

    def test_consumer_tp_lockstep_retirement_waits_for_all_ranks(self, monkeypatch):
        self._configure_packed_env(monkeypatch)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 2)
        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(
                is_producer=False, tp_size=2, dcp_size=2, packed_staging_rows=4
            )
        )
        worker.tp_rank = 0
        worker.tp_size = 2
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(),
            rows=StagingRows(4),
        )
        worker._stage3_packed = packed
        taken = packed.rows.take(3)
        assert taken is not None
        packed.recv_rows["req-tp"] = taken
        packed.local_retired["req-tp"] = True

        fake_tp_group = SimpleNamespace(world_size=2, cpu_group="fake-cpu")
        monkeypatch.setattr(worker, "_stage3_tp_group", lambda: fake_tp_group)

        # Step 1: rank 0 retired, rank 1 still unpacking -> rows stay held.
        def _all_gather_step1(out_list, local_obj, group=None):
            out_list[0] = dict(local_obj)
            out_list[1] = {}

        monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_step1)
        worker._drain_stage3_packed_pending_loads()
        assert "req-tp" in packed.recv_rows
        assert packed.rows.num_free == 1

        # Step 2: rank 1 retires -> rows returned on rank 0.
        def _all_gather_step2(out_list, local_obj, group=None):
            out_list[0] = dict(local_obj)
            out_list[1] = {"req-tp": True}

        monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_step2)
        worker._drain_stage3_packed_pending_loads()
        assert "req-tp" not in packed.recv_rows
        assert packed.rows.num_free == 4

    def test_consumer_quarantine_reclaims_after_ttl_and_fails_unschedulable(
        self, monkeypatch
    ):
        self._configure_packed_env(monkeypatch)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 1)
        monkeypatch.setattr(tc.dist_utils, "get_p2p_wait_pull_timeout", lambda: 10)
        monkeypatch.setattr(tc.dist_utils, "get_raiden_registry_ttl_s", lambda: 20.0)
        now = {"t": 1000.0}
        monkeypatch.setattr(tc.time, "time", lambda: now["t"])
        monkeypatch.setattr(
            "vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging.time.time",
            lambda: now["t"],
        )

        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=False, tp_size=1, packed_staging_rows=4)
        )
        worker.tp_rank = 0
        worker.tp_size = 1
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "dst-unit-0"
        worker._raiden_controller_address = "10.0.0.2:47700"
        worker._raiden_controller_facade = MagicMock()
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine
        worker._stage3_source_facades["10.0.0.1:47700"] = MagicMock()
        monkeypatch.setattr(
            worker, "_stage3_source_work_units", lambda _m: ["src-unit-0"]
        )
        monkeypatch.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
        monkeypatch.setattr(worker, "_stage3_tp_group", lambda: None)
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["pool0"]),
            rows=StagingRows(4),
        )
        worker._stage3_packed = packed

        dispatched: list[str] = []
        released: list[str] = []
        monkeypatch.setattr(
            worker,
            "_dispatch_stage3_load_submit",
            lambda pending, synchronous=False: (
                dispatched.append(pending.destination_req_id),
                worker._stage3_controller_accepted.add(pending.destination_req_id),
            ),
        )
        monkeypatch.setattr(
            worker,
            "_stage3_release_producer_registration",
            lambda req_id, _m, synchronous=False: released.append(req_id),
        )

        def _load_meta(src_id: str, uuid: int, blocks: list[int]):
            return _Stage3LoadMeta(
                uuid=uuid,
                source_req_id=src_id,
                local_block_ids=blocks,
                num_tokens=len(blocks) * 512,
                src_controller_address="10.0.0.1:47700",
                src_job_name="prefill",
                src_engine_id="prefill-engine",
                src_data_replica_idx=0,
                src_parallelism=1,
                skip_tokens=0,
            )

        meta_q: Any = TPUConnectorMetadata()
        meta_q.reqs_to_load["reqQ"] = _load_meta("srcQ", 301, [10, 11, 12])
        worker._submit_stage3_loads(meta_q, engine, synchronous=False)
        worker._stage3_pending_controller_failures["reqQ"] = 999.0
        worker.get_finished(finished_req_ids=set())
        assert packed.rows.num_free == 1
        assert "reqQ" in packed.quarantined

        meta_mix: Any = TPUConnectorMetadata()
        meta_mix.reqs_to_load["reqBig"] = _load_meta("srcBig", 302, [20, 21])
        meta_mix.reqs_to_load["reqTiny"] = _load_meta("srcTiny", 303, [30])
        worker._submit_stage3_loads(meta_mix, engine, synchronous=False)
        assert "reqBig" in worker._failed_recving
        assert "reqBig" not in dispatched
        assert "reqBig" in released
        assert "reqTiny" in dispatched
        assert not packed.pending_loads

        meta_inline: Any = TPUConnectorMetadata()
        meta_inline.reqs_to_load["reqInlineBig"] = _load_meta(
            "srcInlineBig", 304, [40, 41]
        )
        worker._submit_stage3_loads(meta_inline, engine, synchronous=True)
        assert "reqInlineBig" in worker._failed_recving
        assert "reqInlineBig" in released

        engine.poll_stats.return_value = ([], [], ["srcTiny"])
        worker.get_finished(finished_req_ids=set())
        assert packed.rows.num_free == 1

        now["t"] = 1031.0
        engine.poll_stats.return_value = ([], [], [])
        worker.get_finished(finished_req_ids=set())
        assert not packed.quarantined
        assert packed.rows.num_free == 4

        meta_ok: Any = TPUConnectorMetadata()
        meta_ok.reqs_to_load["reqRecovered"] = _load_meta("srcRec", 305, [50, 51, 52])
        worker._submit_stage3_loads(meta_ok, engine, synchronous=False)
        assert "reqRecovered" in dispatched
        assert packed.rows.num_free == 1

    def test_consumer_inline_backpressure_skips_already_landed_reqs(self, monkeypatch):
        self._configure_packed_env(monkeypatch)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 1)

        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=False, tp_size=1, packed_staging_rows=4)
        )
        worker.tp_rank = 0
        worker.tp_size = 1
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "dst-unit-0"
        worker._raiden_controller_address = "10.0.0.2:47700"
        worker._raiden_controller_facade = MagicMock()
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine
        worker._stage3_source_facades["10.0.0.1:47700"] = MagicMock()
        monkeypatch.setattr(
            worker, "_stage3_source_work_units", lambda _m: ["src-unit-0"]
        )
        monkeypatch.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
        monkeypatch.setattr(worker, "_stage3_tp_group", lambda: None)
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["pool0"]),
            rows=StagingRows(4),
        )
        worker._stage3_packed = packed

        prev_rows = packed.rows.take(3)
        assert prev_rows is not None
        packed.recv_rows["reqPrev"] = prev_rows
        packed.unpacked_reqs.add("reqPrev")
        packed.unpacking.append((["reqPrev"], "evt-prev"))
        retired = {"done": False}

        def _poll_event(_ev):
            if not retired["done"]:
                retired["done"] = True
                return False
            return True

        monkeypatch.setattr(ps, "event_is_retired", _poll_event)
        waited_sets: list[set[str]] = []
        monkeypatch.setattr(
            worker,
            "_wait_for_recving",
            lambda req_ids: waited_sets.append(set(req_ids)),
        )
        dispatched: list[str] = []
        monkeypatch.setattr(
            worker,
            "_dispatch_stage3_load_submit",
            lambda pending, synchronous=False: dispatched.append(
                pending.destination_req_id
            ),
        )

        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["reqNext"] = _Stage3LoadMeta(
            uuid=401,
            source_req_id="srcNext",
            local_block_ids=[10, 11, 12],
            num_tokens=1536,
            src_controller_address="10.0.0.1:47700",
            src_job_name="prefill",
            src_engine_id="prefill-engine",
            src_data_replica_idx=0,
            src_parallelism=1,
            skip_tokens=0,
        )
        worker._submit_stage3_loads(meta, engine, synchronous=True)

        assert waited_sets == []
        assert "reqPrev" not in packed.recv_rows
        assert dispatched == ["reqNext"]
        assert packed.rows.num_free == 1

    def test_consumer_tp_drain_broadcast_rank1_follows_rank0(self, monkeypatch):
        self._configure_packed_env(monkeypatch)
        cfg = minimax_m3_vllm_config(
            is_producer=False, tp_size=2, dcp_size=2, packed_staging_rows=4
        )

        def _make_rank_worker(rank: int, rows_obj: Any) -> TPURaidenConnectorWorker:
            monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: rank)
            monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 2)
            w = TPURaidenConnectorWorker(cfg)
            w.tp_rank = rank
            w.tp_size = 2
            w._stage3_row_geometry = {TAG_MM3_PACKED: (65536, 65536)}
            w._raiden_work_unit = f"dst-unit-{rank}"
            w._raiden_controller_address = "10.0.0.2:47700"
            w._raiden_controller_facade = MagicMock()
            w._stage3_packed = PackedStage3StagingController(
                tag=TAG_MM3_PACKED,
                staging=MagicMock(pools=["pool0"]),
                rows=rows_obj,
            )
            return w

        worker0 = _make_rank_worker(0, StagingRows(4))
        forbidden_rows = MagicMock()
        forbidden_rows.take.side_effect = AssertionError("rank 1 called take()")
        forbidden_rows.give.side_effect = AssertionError("rank 1 called give()")
        worker1 = _make_rank_worker(1, forbidden_rows)
        assert worker0._stage3_packed is not None
        assert worker1._stage3_packed is not None
        q_rows = worker0._stage3_packed.rows.take(2)
        assert q_rows is not None
        worker0._stage3_packed.quarantined["reqOld"] = (q_rows, 9e12)

        captured_broadcast: dict[str, Any] = {}

        def _bcast_rank0(obj, src=0):
            assert src == 0
            captured_broadcast["payload"] = obj
            return obj

        def _bcast_rank1(_obj, src=0):
            assert src == 0
            return captured_broadcast["payload"]

        tp_group0 = SimpleNamespace(
            world_size=2, cpu_group="cpu", broadcast_object=_bcast_rank0
        )
        tp_group1 = SimpleNamespace(
            world_size=2, cpu_group="cpu", broadcast_object=_bcast_rank1
        )
        monkeypatch.setattr(worker0, "_stage3_tp_group", lambda: tp_group0)
        monkeypatch.setattr(worker1, "_stage3_tp_group", lambda: tp_group1)

        released_r0: list[str] = []
        released_r1: list[str] = []
        monkeypatch.setattr(
            worker0,
            "_stage3_release_producer_registration",
            lambda req_id, _m, synchronous=False: released_r0.append(req_id),
        )
        monkeypatch.setattr(
            worker1,
            "_stage3_release_producer_registration",
            lambda req_id, _m, synchronous=False: released_r1.append(req_id),
        )
        dispatched_r0: list[tuple[str, list[int]]] = []
        dispatched_r1: list[tuple[str, list[int]]] = []
        monkeypatch.setattr(
            worker0,
            "_dispatch_one_stage3_load",
            lambda **kw: dispatched_r0.append(
                (kw["destination_req_id"], list(kw["dst_transfer_blocks"]))
            ),
        )
        monkeypatch.setattr(
            worker1,
            "_dispatch_one_stage3_load",
            lambda **kw: dispatched_r1.append(
                (kw["destination_req_id"], list(kw["dst_transfer_blocks"]))
            ),
        )

        def _enqueue_same(w: TPURaidenConnectorWorker):
            assert w._stage3_packed is not None
            for req_id, uuid, blocks in [
                ("reqAbort", 501, [10, 11]),
                ("reqUnsched", 502, [20, 21, 22]),
                ("reqOk", 503, [30, 31]),
            ]:
                meta = _Stage3LoadMeta(
                    uuid=uuid,
                    source_req_id=f"src-{req_id}",
                    local_block_ids=blocks,
                    num_tokens=len(blocks) * 256,
                    src_controller_address="10.0.0.1:47700",
                    src_job_name="prefill",
                    src_engine_id="prefill-engine",
                    src_data_replica_idx=0,
                    src_parallelism=2,
                    skip_tokens=0,
                )
                w._load_block_ids[req_id] = list(blocks)
                w._stage3_submitted_load_metas[req_id] = meta
                w._stage3_packed.pending_loads.append((req_id, meta, False))

        _enqueue_same(worker0)
        _enqueue_same(worker1)

        worker0._drain_stage3_packed_pending_loads(finished_req_ids={"reqAbort"})
        worker1._drain_stage3_packed_pending_loads(finished_req_ids={"reqAbort"})

        assert dispatched_r0 == dispatched_r1
        assert len(dispatched_r0) == 1 and dispatched_r0[0][0] == "reqOk"
        assert worker0._stage3_packed.recv_rows == worker1._stage3_packed.recv_rows
        assert worker0._failed_recving == {"reqAbort", "reqUnsched"}
        assert worker1._failed_recving == {"reqAbort", "reqUnsched"}
        assert sorted(released_r0) == ["reqAbort", "reqUnsched"]
        assert released_r1 == []


class TestStage3SlicePlan:
    def test_unsliced_and_short_requests_stay_wire_identical(self):
        for slice_pages in (0, 6, 10):
            plan = stage3_slice_plan(
                req_id="req1",
                uuid=500,
                num_tokens=6 * 1024 - 17,
                logical_block_tokens=1024,
                slice_pages=slice_pages,
                skip_tokens=2 * 1024,
            )
            assert plan.num_pages == 6
            assert plan.prefix_pages == 2
            assert len(plan.slices) == 1
            assert not plan.skipped_slices
            s0 = plan.slices[0]
            assert s0.slice_index == 0
            assert s0.slice_req_id == "req1"
            assert s0.slice_uuid == 500
            assert (s0.start_page, s0.end_page) == (0, 6)
            assert s0.slice_num_tokens == 6 * 1024 - 17
            assert s0.has_draft is True
            assert s0.skip_pages == 2
            assert (s0.local_start, s0.local_end) == (0, 4)

    def test_suffix_first_partition_skips_and_draft_swa_alignment(self):
        from vllm_torchtpu.offload.draft_swa import draft_swa_first_block

        # N=7 pages (7*1024 - 33 tokens), T=3 -> slices [4,7), [1,4), [0,1).
        num_tokens = 7 * 1024 - 33
        plan = stage3_slice_plan(
            req_id="req7",
            uuid=900,
            num_tokens=num_tokens,
            logical_block_tokens=1024,
            slice_pages=3,
            skip_tokens=2 * 1024,
        )
        assert plan.num_pages == 7
        assert plan.prefix_pages == 2
        assert [(s.start_page, s.end_page) for s in plan.slices] == [
            (4, 7),
            (1, 4),
            (0, 1),
        ]
        assert [s.slice_req_id for s in plan.slices] == ["req7", "req7#s1", "req7#s2"]
        assert [s.slice_uuid for s in plan.slices] == [900, 901, 902]
        assert [s.has_draft for s in plan.slices] == [True, False, False]
        assert [s.slice_num_tokens for s in plan.slices] == [
            3 * 1024 - 33,
            3 * 1024,
            1 * 1024,
        ]
        assert [s.skip_pages for s in plan.slices] == [0, 1, 1]
        assert [(s.local_start, s.local_end) for s in plan.slices] == [
            (2, 5),
            (0, 2),
            (0, 0),
        ]
        assert [s.slice_req_id for s in plan.needed_slices] == ["req7", "req7#s1"]
        assert [s.slice_req_id for s in plan.skipped_slices] == ["req7#s2"]

        # Tail slice DraftSWA global first block matches full-request first block
        # whenever T >= draft_swa_max_tail_blocks(W=4096, B=1024) == 5.
        big_tokens = 14 * 1024 - 19
        big_plan = stage3_slice_plan(
            req_id="req14",
            uuid=10,
            num_tokens=big_tokens,
            logical_block_tokens=1024,
            slice_pages=6,
            skip_tokens=11 * 1024,
        )
        tail = big_plan.slices[0]
        assert tail.start_page == 8
        assert draft_swa_first_block(
            tail.slice_num_tokens, 4096, 1024
        ) + tail.start_page == draft_swa_first_block(big_tokens, 4096, 1024)
        # skip_tokens=11*1024 lands inside tail slice [8,14): skips 3 pages in tail.
        assert tail.skip_pages == 3
        assert (tail.local_start, tail.local_end) == (0, 3)
        assert [s.slice_req_id for s in big_plan.needed_slices] == ["req14"]
        assert [s.slice_req_id for s in big_plan.skipped_slices] == [
            "req14#s1",
            "req14#s2",
        ]

    @pytest.mark.parametrize(
        "kwargs",
        [
            dict(num_tokens=0, logical_block_tokens=1024, slice_pages=4, skip_tokens=0),
            dict(num_tokens=1024, logical_block_tokens=0, slice_pages=4, skip_tokens=0),
            dict(
                num_tokens=1024,
                logical_block_tokens=1024,
                slice_pages=-1,
                skip_tokens=0,
            ),
            dict(
                num_tokens=2048,
                logical_block_tokens=1024,
                slice_pages=1,
                skip_tokens=-1,
            ),
            dict(
                num_tokens=2048,
                logical_block_tokens=1024,
                slice_pages=1,
                skip_tokens=512,
            ),
            dict(
                num_tokens=2048,
                logical_block_tokens=1024,
                slice_pages=1,
                skip_tokens=2048,
            ),
        ],
    )
    def test_invalid_inputs_rejected(self, kwargs):
        with pytest.raises(ValueError):
            stage3_slice_plan(req_id="bad", uuid=1, **kwargs)


class TestStage3SlicedProducerLifecycle:
    @staticmethod
    def _configure_env(monkeypatch, slice_pages: int = 2) -> None:
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_SLICE_PAGES", str(slice_pages))

    def test_multi_slice_send_tail_only_draft_pinning_and_mixed_cancel(
        self, monkeypatch
    ):
        self._configure_env(monkeypatch, slice_pages=2)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)
        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=True, packed_staging_rows=4)
        )
        worker._pd_send_results = tc.RaidenSendResults()
        worker.tp_rank = 0
        worker.tp_size = 8
        row_bytes = 4096 * 16
        draft_row_bytes = 4096 * 4
        worker._stage3_row_geometry = {
            TAG_MM3_PACKED: (row_bytes, row_bytes),
            TAG_MM3_DRAFT_PACKED: (draft_row_bytes, draft_row_bytes),
        }
        worker._raiden_work_unit = "unit-0"
        worker._raiden_controller_address = "10.0.0.1:47700"
        fake_facade = MagicMock()
        fake_facade.get_request_block_status = None
        worker._raiden_controller_facade = fake_facade
        worker._raiden_transfer_engine = MagicMock()
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])

        packed_target_calls: list[tuple[list[int], list[int]]] = []
        packed_draft_calls: list[tuple[list[int], list[int]]] = []
        fake_staging = MagicMock()
        fake_staging.pack.side_effect = lambda blocks, rows: packed_target_calls.append(
            (list(blocks), list(rows))
        )
        fake_draft_staging = MagicMock()
        fake_draft_staging.pack.side_effect = lambda blocks, rows: (
            packed_draft_calls.append((list(blocks), list(rows)))
        )
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=fake_staging,
            rows=StagingRows(4),
            slice_pages=2,
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=fake_draft_staging,
            draft_rows=StagingRows(4),
            draft_sliding_window=512,
        )
        worker._stage3_packed = packed
        monkeypatch.setattr(packed, "sync_staging", lambda: None)

        registered: list[dict[str, Any]] = []

        def _reg(**kwargs):
            if kwargs["req_id"] == "req1#s2":
                raise RuntimeError(
                    "Request block registration was cancelled for req1#s2"
                )
            registered.append(dict(kwargs))

        fake_facade.register_request_blocks.side_effect = _reg

        # 6 pages (logical_block_tokens=128*4=512 -> 3072 tokens), T=2, R=4:
        # slices: req1 ([4,6), draft), req1#s1 ([2,4)), req1#s2 ([0,2)).
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req1"] = SendMeta(
            uuid=100,
            local_block_ids=[10, 11, 12, 13, 14, 15],
            num_tokens=3072,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta)

        # Wave 1 registers req1 + req1#s1 (4/4 target rows); req1#s2 waits.
        assert [r["req_id"] for r in registered] == ["req1", "req1#s1"]
        assert [r["uuid"] for r in registered] == [100, 101]
        assert [s.tag for s in registered[0]["pool_spans"]] == [
            TAG_MM3_PACKED,
            TAG_MM3_DRAFT_PACKED,
        ]
        assert [s.tag for s in registered[1]["pool_spans"]] == [TAG_MM3_PACKED]
        assert worker._stage3_registered_sends["req1"].local_block_ids == (14, 15)
        assert worker._stage3_registered_sends["req1#s1"].local_block_ids == (12, 13)
        assert [blocks for blocks, _ in packed_target_calls] == [[14, 15, 12, 13]]
        assert [blocks for blocks, _ in packed_draft_calls] == [[15]]
        assert packed.rows.num_free == 0
        # For slice_num_tokens=1024, W=512, B=512, only the last block is live in SWA.
        assert packed.draft_rows is not None and packed.draft_rows.num_free == 3
        assert list(packed.pending_send_ids) == ["req1#s2"]

        # Replaying identical SendMeta mid-flight is idempotent.
        worker._register_stage3_request_row_spans(meta)
        assert len(registered) == 2

        # Tail slice req1 finishes -> its rows return immediately, req1#s2 drains
        # and hits already-cancelled (records cancelled), but base req1 stays pinned
        # and no slice ID leaks into _pd_send_results until req1#s1 also finishes.
        worker._raiden_transfer_engine.poll_stats.return_value = (["req1"], [], [])
        done_send, _ = worker.get_finished()
        assert done_send == set()
        assert worker._pd_send_results.outcomes == {}
        assert "req1" not in packed.send_rows
        assert "req1" not in packed.draft_send_rows
        assert packed.rows.num_free == 2
        assert packed.draft_rows.num_free == 4
        assert not packed.pending_send_ids

        # Next poll drains req1#s2's cancelled outcome, still waiting on req1#s1.
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])
        done_send, _ = worker.get_finished()
        assert done_send == set()
        assert worker._pd_send_results.outcomes == {}

        # Final slice req1#s1 finishes -> base req1 is reported ONCE, outcome=SUCCESS,
        # and all slice aggregation dicts are empty.
        worker._raiden_transfer_engine.poll_stats.return_value = (["req1#s1"], [], [])
        done_send, _ = worker.get_finished()
        assert done_send == {"req1"}
        assert packed.rows.num_free == 4
        assert not worker._stage3_send_slices
        assert not worker._stage3_send_slice_to_base
        assert not worker._stage3_send_slice_outcomes
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {"req1": tc.RaidenSendOutcome.SUCCESS}

        # Partial replay after single-slice tombstone expiry must not re-queue.
        worker._stage3_terminal_sends.pop("req1#s1", None)
        worker._register_stage3_request_row_spans(meta)
        assert not packed.pending_send_ids
        assert not worker._stage3_send_slices

    def test_producer_ttl_expiration_cascades_to_queued_sibling_slices(
        self, monkeypatch
    ):
        self._configure_env(monkeypatch, slice_pages=2)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)
        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=True, packed_staging_rows=2)
        )
        worker._pd_send_results = tc.RaidenSendResults()
        worker.tp_rank = 0
        worker.tp_size = 8
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "unit-0"
        worker._raiden_controller_address = "10.0.0.1:47700"
        fake_facade = MagicMock()
        fake_facade.get_request_block_status = None
        cancelled: list[tuple[str, int]] = []
        fake_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )
        worker._raiden_controller_facade = fake_facade
        worker._raiden_transfer_engine = MagicMock()
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])

        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(),
            rows=StagingRows(2),
            slice_pages=2,
        )
        worker._stage3_packed = packed
        monkeypatch.setattr(packed, "sync_staging", lambda: None)

        # R_p = T = 2, N = 6: req1 registered in wave 1; req1#s1 and req1#s2 wait.
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req1"] = SendMeta(
            uuid=100,
            local_block_ids=[10, 11, 12, 13, 14, 15],
            num_tokens=3072,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta)
        assert set(packed.pending_send_ids) == {"req1#s1", "req1#s2"}
        assert packed.rows.num_free == 0

        # Expire req1's TTL -> single sweep cancels req1, drops & seals both
        # queued siblings, frees rows, and reports base req1 in one TTL.
        reg = worker._stage3_registered_sends["req1"]
        worker._stage3_registered_sends["req1"] = tc.dataclasses.replace(
            reg, expiration_time=1.0
        )
        done_send, _ = worker.get_finished()
        assert done_send == {"req1"}
        assert not packed.pending_send_ids
        assert packed.rows.num_free == 2
        assert cancelled == [("req1", 100), ("req1#s1", 101), ("req1#s2", 102)]
        assert not worker._stage3_send_slices
        assert not worker._stage3_send_slice_to_base
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {"req1": tc.RaidenSendOutcome.UNCLAIMED_TIMEOUT}

    @staticmethod
    def _make_producer_with_status_probe(
        monkeypatch, *, packed_rows: int, slice_pages: int
    ):
        TestPackedStage3WorkerLifecycle._configure_packed_env(monkeypatch)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)
        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=True, packed_staging_rows=packed_rows)
        )
        worker._pd_send_results = tc.RaidenSendResults()
        worker.tp_rank = 0
        worker.tp_size = 8
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "unit-0"
        worker._raiden_controller_address = "10.0.0.1:47700"
        statuses: dict[tuple[str, int], int] = {}
        probe_calls: list[list[tuple[str, int]]] = []
        registered_ids: list[str] = []

        class _Facade:
            def register_request_blocks(self, **kwargs):
                registered_ids.append(kwargs["req_id"])

            def complete_request_blocks(self, **kwargs):
                return None

            def cancel_request_blocks_if_unclaimed(self, **kwargs):
                return True

            def get_request_block_status(self, keys):
                key_list = list(keys)
                probe_calls.append(key_list)
                return [statuses.get(k, 2) for k in key_list]

        facade = _Facade()
        worker._raiden_controller_facade = facade
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine
        packed_blocks: list[list[int]] = []
        fake_staging = MagicMock()
        fake_staging.pack.side_effect = lambda blocks, rows: packed_blocks.append(
            list(blocks)
        )
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=fake_staging,
            rows=StagingRows(packed_rows),
            slice_pages=slice_pages,
        )
        monkeypatch.setattr(packed, "sync_staging", lambda: None)
        worker._stage3_packed = packed
        return (
            worker,
            engine,
            facade,
            packed,
            statuses,
            probe_calls,
            packed_blocks,
            registered_ids,
        )

    def test_sibling_terminal_triggers_immediate_cancel_probe_and_row_reclaim(
        self, monkeypatch
    ):
        (
            worker,
            engine,
            _facade,
            packed,
            statuses,
            probe_calls,
            _packed_blocks,
            registered_ids,
        ) = self._make_producer_with_status_probe(
            monkeypatch, packed_rows=6, slice_pages=2
        )
        fake_clock = {"t": 1000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 3600.0)

        meta = TPUConnectorMetadata()
        meta.reqs_to_send["reqA"] = SendMeta(
            uuid=100,
            local_block_ids=[10, 11, 12, 13, 14, 15],
            num_tokens=3072,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta)
        assert registered_ids == ["reqA", "reqA#s1", "reqA#s2"]
        assert packed.rows.num_free == 0

        # Poll 1: no slice done -> long 3600s grace suppresses probing.
        assert worker.get_finished() == (set(), set())
        assert probe_calls == []

        # Poll 2 (+1ms): tail reqA completes natively; reqA#s1 cancelled (4),
        # reqA#s2 still active (2). Both siblings probed in one batch RPC.
        fake_clock["t"] += 0.001
        statuses[("reqA#s1", 101)] = 4
        statuses[("reqA#s2", 102)] = 2
        engine.poll_stats.return_value = (["reqA"], [], [])
        assert worker.get_finished() == (set(), set())
        assert probe_calls == [[("reqA#s1", 101), ("reqA#s2", 102)]]
        assert "reqA" not in packed.send_rows
        assert "reqA#s1" not in packed.send_rows
        assert "reqA#s2" in packed.send_rows
        assert packed.rows.num_free == 4

        # Poll 3 (+10ms < 50ms fast interval): reqA#s2 is NOT re-probed.
        fake_clock["t"] += 0.01
        engine.poll_stats.return_value = ([], [], [])
        assert worker.get_finished() == (set(), set())
        assert len(probe_calls) == 1

        # Poll 4 (+60ms >= 50ms): reqA#s2 re-probed and cancelled -> base finishes.
        fake_clock["t"] += 0.06
        statuses[("reqA#s2", 102)] = 4
        done_sending, done_recving = worker.get_finished()
        assert done_sending == {"reqA"}
        assert done_recving == set()
        assert len(probe_calls) == 2
        assert probe_calls[1] == [("reqA#s2", 102)]
        assert packed.rows.num_free == 6
        assert not worker._stage3_send_slices
        assert not worker._stage3_sibling_fast_probed
        assert not worker._stage3_status_probe_at
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {"reqA": tc.RaidenSendOutcome.SUCCESS}

    def test_backpressure_caps_status_probe_interval_even_after_long_grace_armed(
        self, monkeypatch
    ):
        (
            worker,
            _engine,
            _facade,
            packed,
            statuses,
            probe_calls,
            _packed_blocks,
            registered_ids,
        ) = self._make_producer_with_status_probe(
            monkeypatch, packed_rows=4, slice_pages=0
        )
        fake_clock = {"t": 2000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 3600.0)

        meta1 = TPUConnectorMetadata()
        meta1.reqs_to_send["req1"] = SendMeta(
            uuid=201,
            local_block_ids=[1, 2, 3, 4],
            num_tokens=2048,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta1)
        assert packed.rows.num_free == 0

        # Poll 1 arms grace; Poll 2 at +0.10s without pending sends obeys 3600s.
        assert worker.get_finished() == (set(), set())
        fake_clock["t"] += 0.10
        assert worker.get_finished() == (set(), set())
        assert probe_calls == []

        # Queue req2 -> backpressure activates; req1 aged 0.10s >= 0.05s,
        # so Poll 3 probes req1, reclaims rows, and drains req2 on same poll.
        statuses[("req1", 201)] = 4
        meta2 = TPUConnectorMetadata()
        meta2.reqs_to_send["req2"] = SendMeta(
            uuid=202,
            local_block_ids=[5, 6],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta2)
        assert [r for r, _ in packed.pending_sends] == ["req2"]

        done_sending, _ = worker.get_finished()
        assert done_sending == {"req1"}
        assert probe_calls == [[("req1", 201)]]
        assert "req1" not in packed.send_rows
        assert "req2" in packed.send_rows
        assert registered_ids == ["req1", "req2"]
        assert packed.rows.num_free == 2
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {"req1": tc.RaidenSendOutcome.UNCLAIMED_TIMEOUT}

    def test_pending_send_prepack_cancel_elision_skips_pack_and_preserves_unknown(
        self, monkeypatch
    ):
        (
            worker,
            engine,
            _facade,
            packed,
            statuses,
            probe_calls,
            packed_blocks,
            registered_ids,
        ) = self._make_producer_with_status_probe(
            monkeypatch, packed_rows=2, slice_pages=2
        )
        fake_clock = {"t": 3000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 3600.0)

        meta = TPUConnectorMetadata()
        meta.reqs_to_send["reqS"] = SendMeta(
            uuid=300,
            local_block_ids=[10, 11, 12, 13, 14, 15],
            num_tokens=3072,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta)
        assert registered_ids == ["reqS"]
        assert [r for r, _ in packed.pending_sends] == ["reqS#s1", "reqS#s2"]
        assert packed_blocks == [[14, 15]]

        # Consumer cancelled #s1 (4), while #s2 is unregistered UNKNOWN (1).
        statuses[("reqS#s1", 301)] = 4
        statuses[("reqS#s2", 302)] = 1
        engine.poll_stats.return_value = (["reqS"], [], [])
        done_sending, _ = worker.get_finished()
        assert done_sending == set()
        assert probe_calls == [[("reqS#s1", 301), ("reqS#s2", 302)]]
        assert "reqS#s1" in worker._stage3_terminal_sends
        assert registered_ids == ["reqS", "reqS#s2"]
        assert packed_blocks == [[14, 15], [10, 11]]
        assert not packed.pending_send_ids

        # Complete #s2 natively -> base reqS finishes cleanly.
        engine.poll_stats.return_value = (["reqS#s2"], [], [])
        done_sending, _ = worker.get_finished()
        assert done_sending == {"reqS"}
        assert packed.rows.num_free == 2
        assert not worker._stage3_send_slices
        assert not worker._stage3_pending_probe_at
        assert not worker._stage3_pending_sibling_fast_probed

    def test_pending_send_single_batch_cancel_unblock_and_error_guards(
        self, monkeypatch
    ):
        (
            worker,
            _engine,
            facade,
            packed,
            statuses,
            probe_calls,
            packed_blocks,
            registered_ids,
        ) = self._make_producer_with_status_probe(
            monkeypatch, packed_rows=4, slice_pages=2
        )
        fake_clock = {"t": 4000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 3600.0)

        # blocker takes 2/4 rows; reqFull (4 pages -> 2 slices) + reqTail (2 pages)
        # wait behind blocker. First test: sliced reqFull cancelled -> collapses
        # in one combined batch RPC with blocker, zero extra packs, unblocks reqTail!
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["blocker"] = SendMeta(
            uuid=400,
            local_block_ids=[1, 2],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta)
        meta2 = TPUConnectorMetadata()
        meta2.reqs_to_send["blocker2"] = SendMeta(
            uuid=401,
            local_block_ids=[3, 4],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta2)
        assert packed.rows.num_free == 0

        meta_q = TPUConnectorMetadata()
        meta_q.reqs_to_send["reqFull"] = SendMeta(
            uuid=410,
            local_block_ids=[20, 21, 22, 23],
            num_tokens=2048,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta_q)
        assert [r for r, _ in packed.pending_sends] == ["reqFull", "reqFull#s1"]
        assert packed_blocks == [[1, 2], [3, 4]]

        # Poll 1 arms grace for registered + pending sends.
        statuses[("blocker", 400)] = 2
        statuses[("blocker2", 401)] = 2
        statuses[("reqFull", 410)] = 4
        statuses[("reqFull#s1", 411)] = 4
        assert worker.get_finished() == (set(), set())
        assert probe_calls == []

        # Poll 2 at +60ms probes BOTH registered + pending in ONE single batch RPC!
        fake_clock["t"] += 0.06
        done_sending, _ = worker.get_finished()
        assert done_sending == {"reqFull"}
        assert probe_calls == [
            [
                ("blocker", 400),
                ("blocker2", 401),
                ("reqFull", 410),
                ("reqFull#s1", 411),
            ]
        ]
        assert packed_blocks == [[1, 2], [3, 4]]
        assert not packed.pending_send_ids
        assert not worker._stage3_send_slices
        assert {"reqFull", "reqFull#s1"} <= set(worker._stage3_terminal_sends)
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes == {"reqFull": tc.RaidenSendOutcome.UNCLAIMED_TIMEOUT}

        # Replay of reqFull is idempotently ignored via tombstones.
        replay = TPUConnectorMetadata()
        replay.reqs_to_send["reqFull"] = meta_q.reqs_to_send["reqFull"]
        worker._register_stage3_request_row_spans(replay)
        assert not packed.pending_send_ids

        # Unsliced head-of-line unblock: free 2 rows (leave 2 free), enqueue a
        # 3-row unsliced send blocked behind 2 free rows + a 2-row send behind it.
        worker._raiden_transfer_engine.poll_stats.return_value = (["blocker2"], [], [])
        assert worker.get_finished() == ({"blocker2"}, set())
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])
        assert packed.rows.num_free == 2
        packed.slice_pages = 0
        meta_hol = TPUConnectorMetadata()
        meta_hol.reqs_to_send["reqBig"] = SendMeta(
            uuid=420,
            local_block_ids=[30, 31, 32],
            num_tokens=1536,
            expiration_time=9e9,
        )
        meta_hol.reqs_to_send["reqSmall"] = SendMeta(
            uuid=421,
            local_block_ids=[40, 41],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta_hol)
        assert [r for r, _ in packed.pending_sends] == ["reqBig", "reqSmall"]
        # probe_s == 0 disables probing for both registered and pending sends.
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 0.0)
        fake_clock["t"] += 1.0
        assert worker.get_finished() == (set(), set())
        assert len(probe_calls) == 1

        # Re-enable probe_s: cancel reqBig -> unblocks & packs reqSmall on same poll!
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 3600.0)
        statuses[("reqBig", 420)] = 4
        statuses[("reqSmall", 421)] = 1
        assert worker.get_finished() == (set(), set())
        fake_clock["t"] += 0.06
        done_sending, _ = worker.get_finished()
        assert done_sending == {"reqBig"}
        assert "reqSmall" in packed.send_rows
        assert "reqBig" not in registered_ids
        assert not packed.pending_send_ids
        results = worker.take_pd_send_results()
        assert results is not None
        assert results.outcomes["reqBig"] == tc.RaidenSendOutcome.UNCLAIMED_TIMEOUT

        # Single-RPC failure guard & wrong-length status response guard.
        meta_err = TPUConnectorMetadata()
        meta_err.reqs_to_send["reqErr"] = SendMeta(
            uuid=430,
            local_block_ids=[50, 51],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta_err)
        assert worker.get_finished() == (set(), set())
        failing_probe = MagicMock(side_effect=RuntimeError("rpc blip"))
        monkeypatch.setattr(facade, "get_request_block_status", failing_probe)
        fake_clock["t"] += 0.06
        assert worker.get_finished() == (set(), set())
        assert failing_probe.call_count == 1
        assert [r for r, _ in packed.pending_sends] == ["reqErr"]

        monkeypatch.setattr(facade, "get_request_block_status", lambda _keys: [])
        fake_clock["t"] += 0.06
        with pytest.raises(RuntimeError, match="statuses for"):
            worker.get_finished()


class TestStage3SlicedConsumerLifecycle:
    @staticmethod
    def _configure_env(monkeypatch, slice_pages: int = 2) -> None:
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_SLICE_PAGES", str(slice_pages))

    def _make_consumer(
        self,
        monkeypatch,
        *,
        packed_rows: int = 4,
        slice_pages: int = 2,
        with_draft: bool = True,
        with_packed: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
        tp_group: Any = None,
    ):
        self._configure_env(monkeypatch, slice_pages=slice_pages)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: tp_size)
        cfg = minimax_m3_vllm_config(
            is_producer=False,
            tp_size=tp_size,
            dcp_size=4,
            packed_staging_rows=packed_rows,
        )
        worker = TPURaidenConnectorWorker(cfg)
        worker.tp_rank = tp_rank
        worker.tp_size = tp_size
        row_bytes = 4096 * 16
        draft_row_bytes = 4096 * 4
        geom = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        if with_draft:
            geom[TAG_MM3_DRAFT_PACKED] = (draft_row_bytes, draft_row_bytes)
        worker._stage3_row_geometry = geom
        worker._raiden_work_unit = f"dst-unit-{tp_rank}"
        worker._raiden_controller_address = "10.0.0.2:47700"
        worker._raiden_controller_facade = MagicMock()
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine
        source_facade = MagicMock()
        source_facade.start_transfer.return_value = True
        source_facade.cancel_request_blocks_if_unclaimed.return_value = True
        worker._stage3_source_facades["10.0.0.1:47700"] = source_facade
        monkeypatch.setattr(
            worker, "_stage3_source_work_units", lambda _m: ["src-unit-0"]
        )
        monkeypatch.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
        monkeypatch.setattr(worker, "_stage3_tp_group", lambda: tp_group)

        unpacked_target: list[tuple[list[int], list[int]]] = []
        unpacked_draft: list[tuple[list[int], list[int]]] = []
        fake_staging = MagicMock(pools=["pool0"])
        fake_staging.unpack.side_effect = lambda rows, blocks: unpacked_target.append(
            (list(rows), list(blocks))
        )
        fake_draft_staging = MagicMock(pools=["dpool0"])
        fake_draft_staging.unpack.side_effect = lambda rows, blocks: (
            unpacked_draft.append((list(rows), list(blocks)))
        )
        packed: PackedStage3StagingController | None = None
        if with_packed:
            packed = PackedStage3StagingController(
                tag=TAG_MM3_PACKED,
                staging=fake_staging,
                rows=StagingRows(packed_rows),
                slice_pages=slice_pages,
                draft_tag=TAG_MM3_DRAFT_PACKED if with_draft else None,
                draft_staging=fake_draft_staging if with_draft else None,
                draft_rows=StagingRows(4) if with_draft else None,
                draft_sliding_window=512 if with_draft else None,
            )
        worker._stage3_packed = packed
        monkeypatch.setattr(ps, "synchronize_tensors", lambda _pools, wait=True: None)
        retired_flag = {"done": True}
        monkeypatch.setattr(ps, "record_fence_event", lambda: "evt-1")
        monkeypatch.setattr(ps, "event_is_retired", lambda _ev: retired_flag["done"])

        submitted_kwargs: dict[str, dict[str, Any]] = {}

        def _inline_dispatch(pending: _Stage3PendingSubmit, synchronous: bool = False):
            task = worker._stage_stage3_submit_task(pending, synchronous=True)
            assert task is not None
            submitted_kwargs[pending.destination_req_id] = dict(task.call_kwargs)
            worker._stage3_controller_accepted.add(pending.destination_req_id)

        monkeypatch.setattr(worker, "_dispatch_stage3_load_submit", _inline_dispatch)
        return (
            worker,
            engine,
            source_facade,
            packed,
            submitted_kwargs,
            unpacked_target,
            unpacked_draft,
            retired_flag,
        )

    @staticmethod
    def _load_meta(
        src_id: str,
        uuid: int,
        blocks: list[int],
        *,
        skip_tokens: int = 0,
        slice_pages: int = 2,
        release_only: bool = False,
        fail_only: bool = False,
        num_tokens: int | None = None,
    ) -> _Stage3LoadMeta:
        if num_tokens is None:
            num_tokens = (len(blocks) + skip_tokens // 512) * 512
        return _Stage3LoadMeta(
            uuid=uuid,
            source_req_id=src_id,
            local_block_ids=blocks,
            num_tokens=num_tokens,
            src_controller_address="10.0.0.1:47700",
            src_job_name="prefill",
            src_engine_id="prefill-engine",
            src_data_replica_idx=0,
            src_parallelism=1,
            skip_tokens=skip_tokens,
            stage3_slice_pages=slice_pages,
            release_only=release_only,
            fail_only=fail_only,
        )

    def test_partial_skip_draft_tail_and_clean_zero_leak_completion(self, monkeypatch):
        (
            worker,
            engine,
            source_facade,
            packed,
            submitted_kwargs,
            unpacked_target,
            unpacked_draft,
            _retired,
        ) = self._make_consumer(monkeypatch, packed_rows=4, slice_pages=2)
        cancelled: list[tuple[str, int]] = []
        source_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )

        # N=6 pages, T=2, skip_tokens=2*512 -> s2=[0,2) skipped & cancelled,
        # s0=[4,6) carries target+draft, s1=[2,4) carries target-only.
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dst1"] = self._load_meta(
            "src1", 200, [50, 51, 52, 53], skip_tokens=1024, slice_pages=2
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        # Flush background submit and cancel workers for skipped-slice cancel.
        worker._stage3_submit_queue.join()
        worker._stage3_cancel_queue.join()

        assert cancelled == [("src1#s2", 202)]
        assert set(submitted_kwargs) == {"dst1#s0", "dst1#s1"}
        assert submitted_kwargs["dst1#s0"]["req_id"] == "src1"
        assert submitted_kwargs["dst1#s0"]["uuid"] == 200
        assert submitted_kwargs["dst1#s0"]["transfer_pool_tags"] == [
            TAG_MM3_PACKED,
            TAG_MM3_DRAFT_PACKED,
        ]
        assert submitted_kwargs["dst1#s1"]["req_id"] == "src1#s1"
        assert submitted_kwargs["dst1#s1"]["uuid"] == 201
        assert submitted_kwargs["dst1#s1"]["transfer_pool_tags"] == [TAG_MM3_PACKED]
        assert packed.rows.num_free == 0

        # Slice 0 lands first: unpacks local_blocks[2:4]=[52, 53], draft tail [53].
        engine.poll_stats.return_value = ([], ["src1"], [])
        _, done_recv = worker.get_finished()
        assert done_recv == set()
        assert len(unpacked_target) == 1 and unpacked_target[0][1] == [52, 53]
        assert len(unpacked_draft) == 1 and unpacked_draft[0][1] == [53]

        # Slice 1 lands: unpacks local_blocks[0:2]=[50, 51], base dst1 completes ONCE.
        engine.poll_stats.return_value = ([], ["src1#s1"], [])
        _, done_recv = worker.get_finished()
        assert done_recv == {"dst1"}
        assert len(unpacked_target) == 2 and unpacked_target[1][1] == [50, 51]
        assert len(unpacked_draft) == 1  # s1 had no draft unpack

        # Scheduler finishes dst1 -> zero spurious cancels and zero leaked entries.
        cancelled.clear()
        engine.poll_stats.return_value = ([], [], [])
        _, done_recv = worker.get_finished(finished_req_ids={"dst1"})
        worker._stage3_submit_queue.join()
        worker._stage3_cancel_queue.join()
        assert done_recv == set()
        assert cancelled == []
        assert not worker._stage3_recv_slices
        assert not worker._stage3_recv_slice_to_base
        assert not worker._stage3_recv_slice_outcomes
        assert not worker._stage3_submitted_loads
        assert not worker._stage3_source_req_ids
        assert not worker._stage3_destination_req_ids
        assert packed.rows.num_free == 4

    def test_inline_synchronous_multi_wave_drains_without_deadlock(self, monkeypatch):
        (
            worker,
            engine,
            _facade,
            packed,
            submitted_kwargs,
            unpacked_target,
            _unpacked_draft,
            _retired,
        ) = self._make_consumer(monkeypatch, packed_rows=2, slice_pages=2)
        monkeypatch.setattr(tc.dist_utils, "get_p2p_wait_pull_timeout", lambda: 0.05)
        # Every poll completes whichever slice is currently active.
        delivered: set[str] = set()
        poll_calls = {"n": 0}

        def _auto_poll():
            poll_calls["n"] += 1
            newly_done = [
                kw["req_id"]
                for kw in submitted_kwargs.values()
                if kw["req_id"] not in delivered
            ]
            delivered.update(newly_done)
            return ([], newly_done, [])

        engine.poll_stats.side_effect = _auto_poll

        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dstW"] = self._load_meta(
            "srcW", 300, [10, 11, 12, 13, 14, 15], skip_tokens=0, slice_pages=2
        )
        worker.process_send_load(meta, wait_for_completion=True)
        assert poll_calls["n"] <= 5
        assert set(submitted_kwargs) == {"dstW#s0", "dstW#s1", "dstW#s2"}
        assert "dstW" in worker._done_recving
        assert [blocks for _, blocks in unpacked_target] == [
            [14, 15],
            [12, 13],
            [10, 11],
        ]
        # Next drain returns final wave's rows.
        worker._drain_stage3_packed_pending_loads()
        assert packed.rows.num_free == 2

    def test_slice_failure_is_all_or_nothing_skips_inflight_sibling_unpack(
        self, monkeypatch
    ):
        (
            worker,
            engine,
            source_facade,
            packed,
            submitted_kwargs,
            unpacked_target,
            _unpacked_draft,
            _retired,
        ) = self._make_consumer(monkeypatch, packed_rows=4, slice_pages=2)
        cancelled: list[tuple[str, int]] = []
        source_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )

        # N=6, T=2, R=4: s0 & s1 active in wave 1, s2 queued in pending_loads.
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dstF"] = self._load_meta(
            "srcF", 400, [20, 21, 22, 23, 24, 25], skip_tokens=0, slice_pages=2
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        assert set(submitted_kwargs) == {"dstF#s0", "dstF#s1"}

        # s0 fails natively -> base dstF fails immediately with ALL 6 blocks,
        # queued s2 is dropped + cancelled on producer, s1 marked pending cleanup.
        engine.poll_stats.return_value = ([], [], ["srcF"])
        _, done_recv = worker.get_finished()
        worker._stage3_submit_queue.join()
        assert done_recv == {"dstF"}
        assert worker._pending_failed_recving == {"dstF"}
        assert worker.get_block_ids_with_load_errors() == {20, 21, 22, 23, 24, 25}
        assert ("srcF#s2", 402) in cancelled
        assert "dstF#s1" in worker._stage3_finished_loads_pending_cleanup

        # Scheduler immediately finishes dstF while s1 is still in flight.
        engine.poll_stats.return_value = ([], [], [])
        _, done_recv = worker.get_finished(finished_req_ids={"dstF"})
        assert done_recv == set()
        assert "dstF" not in worker._stage3_recv_slices

        # Later s1 lands natively -> MUST skip unpack, MUST NOT re-add dstF, and
        # cleans up every remaining dict entry + staging rows.
        engine.poll_stats.return_value = ([], ["srcF#s1"], [])
        _, done_recv = worker.get_finished()
        assert done_recv == set()
        assert unpacked_target == []
        assert "dstF" not in worker._failed_recving
        assert not worker._stage3_recv_slice_outcomes
        assert not worker._stage3_recv_slice_to_base
        assert not worker._stage3_submitted_loads
        worker._drain_stage3_packed_pending_loads()
        assert packed.rows.num_free == 4

    def test_release_only_abort_and_oversized_slice_mismatch(self, monkeypatch):
        (
            worker,
            engine,
            source_facade,
            packed,
            _submitted_kwargs,
            unpacked_target,
            _unpacked_draft,
            _retired,
        ) = self._make_consumer(monkeypatch, packed_rows=4, slice_pages=2)
        cancelled: list[tuple[str, int]] = []
        source_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )

        # Full local hit release_only cancels ALL 3 slices synchronously.
        meta_rel: Any = TPUConnectorMetadata()
        meta_rel.reqs_to_load["dstRel"] = self._load_meta(
            "srcRel",
            500,
            [],
            num_tokens=6 * 512,
            slice_pages=2,
            release_only=True,
        )
        worker._submit_stage3_loads(meta_rel, engine, synchronous=True)
        assert cancelled == [("srcRel", 500), ("srcRel#s1", 501), ("srcRel#s2", 502)]

        # Scheduler abort expands to active + queued slices.
        cancelled.clear()
        meta_ab: Any = TPUConnectorMetadata()
        meta_ab.reqs_to_load["dstAb"] = self._load_meta(
            "srcAb", 600, [30, 31, 32, 33, 34, 35], slice_pages=2
        )
        worker._submit_stage3_loads(meta_ab, engine, synchronous=False)
        engine.poll_stats.return_value = ([], [], [])
        _, done_recv = worker.get_finished(finished_req_ids={"dstAb"})
        worker._stage3_submit_queue.join()
        assert done_recv == {"dstAb"}
        assert ("srcAb#s2", 602) in cancelled
        engine.poll_stats.return_value = ([], ["srcAb", "srcAb#s1"], [])
        _, done_recv = worker.get_finished()
        assert done_recv == set()
        assert unpacked_target == []
        assert not worker._stage3_recv_slice_to_base

        # Mismatched producer slice_pages=4 vs consumer slice_pages=2 fails closed
        # before binding any child slice and cancels producer registrations.
        cancelled.clear()
        meta_bad: Any = TPUConnectorMetadata()
        meta_bad.reqs_to_load["dstBad"] = self._load_meta(
            "srcBad",
            700,
            [40, 41, 42, 43, 44, 45],
            slice_pages=4,
        )
        worker._submit_stage3_loads(meta_bad, engine, synchronous=True)
        assert "dstBad" in worker._failed_recving
        assert worker._failed_block_ids >= {40, 41, 42, 43, 44, 45}
        assert cancelled == [("srcBad", 700), ("srcBad#s1", 701)]
        assert not worker._stage3_recv_slices
        assert not worker._stage3_recv_slice_to_base

        # Unsliced 3-block request against consumer slice_pages=2 (even with
        # packed_rows=4) is rejected pre-arm by enqueue_load so C++ max_blocks
        # / bounded host staging can never overflow.
        cancelled.clear()
        meta_unsliced_big: Any = TPUConnectorMetadata()
        meta_unsliced_big.reqs_to_load["dstUnslicedBig"] = self._load_meta(
            "srcUnslicedBig",
            705,
            [46, 47, 48],
            slice_pages=0,
        )
        worker._submit_stage3_loads(meta_unsliced_big, engine, synchronous=True)
        assert "dstUnslicedBig" in worker._failed_recving
        assert cancelled == [("srcUnslicedBig", 705)]

    def test_partial_skip_inside_slice_wires_skip_tokens_and_dst_skip_bytes(
        self, monkeypatch
    ):
        (
            worker,
            engine,
            source_facade,
            _packed,
            submitted_kwargs,
            unpacked_target,
            unpacked_draft,
            _retired,
        ) = self._make_consumer(monkeypatch, packed_rows=6, slice_pages=2)
        row_bytes = 4096 * 16
        cancelled: list[tuple[str, int]] = []
        source_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )

        # Case A: partial skip (1 page = 512 tokens) inside non-tail slice s2=[0,2).
        meta_a: Any = TPUConnectorMetadata()
        meta_a.reqs_to_load["dstP"] = self._load_meta(
            "srcP", 810, [61, 62, 63, 64, 65], skip_tokens=512, slice_pages=2
        )
        worker._submit_stage3_loads(meta_a, engine, synchronous=False)
        assert worker._stage3_submitted_load_metas["dstP#s2"].skip_tokens == 512
        assert submitted_kwargs["dstP#s2"]["transfer_pool_tags"] == [TAG_MM3_PACKED]
        assert submitted_kwargs["dstP#s2"]["dst_skip_bytes"] == [row_bytes]
        assert "dst_skip_bytes" not in submitted_kwargs["dstP#s1"]
        assert "dst_skip_bytes" not in submitted_kwargs["dstP#s0"]

        # Case B: partial skip (3 pages = 1536 tokens) inside tail slice s0=[2,4)
        # with DraftSWA (W=512 -> 1 live draft block on the last page).
        submitted_kwargs.clear()
        meta_b: Any = TPUConnectorMetadata()
        meta_b.reqs_to_load["dstT"] = self._load_meta(
            "srcT",
            820,
            [99],
            skip_tokens=1536,
            num_tokens=2048,
            slice_pages=2,
        )
        worker._submit_stage3_loads(meta_b, engine, synchronous=True)
        assert cancelled == [("srcT#s1", 821)]
        assert worker._stage3_submitted_load_metas["dstT#s0"].skip_tokens == 512
        assert submitted_kwargs["dstT#s0"]["transfer_pool_tags"] == [
            TAG_MM3_PACKED,
            TAG_MM3_DRAFT_PACKED,
        ]
        assert submitted_kwargs["dstT#s0"]["dst_skip_bytes"] == [row_bytes, 0]
        engine.poll_stats.return_value = ([], ["srcT"], [])
        _, done_recv = worker.get_finished()
        assert done_recv == {"dstT"}
        assert [blocks for _, blocks in unpacked_target] == [[99]]
        assert [blocks for _, blocks in unpacked_draft] == [[99]]

    def test_tp_multi_rank_gating_for_skipped_slices_and_child_cleanup(
        self, monkeypatch
    ):
        monkeypatch.setattr(
            torch.distributed,
            "all_gather_object",
            lambda out, obj, group=None: out.__setitem__(
                slice(None), [obj for _ in out]
            ),
        )
        captured_broadcast: dict[str, Any] = {}

        def _bcast_rank0(obj, src=0):
            assert src == 0
            captured_broadcast["payload"] = obj
            return obj

        def _bcast_rank1(_obj, src=0):
            assert src == 0
            return captured_broadcast["payload"]

        tp_group0 = SimpleNamespace(
            world_size=2, cpu_group="cpu", broadcast_object=_bcast_rank0
        )
        tp_group1 = SimpleNamespace(
            world_size=2, cpu_group="cpu", broadcast_object=_bcast_rank1
        )
        worker0, engine0, facade0, *_ = self._make_consumer(
            monkeypatch,
            packed_rows=2,
            slice_pages=2,
            tp_rank=0,
            tp_size=2,
            tp_group=tp_group0,
        )
        worker1, engine1, facade1, *_ = self._make_consumer(
            monkeypatch,
            packed_rows=2,
            slice_pages=2,
            tp_rank=1,
            tp_size=2,
            tp_group=tp_group1,
        )
        cancelled0: list[tuple[str, int]] = []
        cancelled1: list[tuple[str, int]] = []
        facade0.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled0.append((req_id, uuid)) or True
        )
        facade1.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled1.append((req_id, uuid)) or True
        )

        # Skip s2=[0,2), pull s0=[4,6) in wave 1, queue s1=[2,4) in pending_loads.
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dstTP"] = self._load_meta(
            "srcTP", 850, [70, 71, 72, 73], skip_tokens=1024, slice_pages=2
        )
        worker0._submit_stage3_loads(meta, engine0, synchronous=False)
        worker1._submit_stage3_loads(meta, engine1, synchronous=False)
        worker0._stage3_submit_queue.join()
        worker1._stage3_submit_queue.join()
        worker0._stage3_cancel_queue.join()
        worker1._stage3_cancel_queue.join()
        assert cancelled0 == [("srcTP#s2", 852)]
        assert cancelled1 == []

        # Fail s0 on both ranks -> queued s1 is dropped & cleaned up; only rank 0
        # may call cancel_request_blocks_if_unclaimed on s1. Simulate the
        # rank-0 submit-outcome broadcast that populates rank 1's accepted set.
        worker1._stage3_controller_accepted.add("dstTP#s0")
        cancelled0.clear()
        cancelled1.clear()
        engine0.poll_stats.return_value = ([], [], ["srcTP"])
        engine1.poll_stats.return_value = ([], [], ["srcTP"])
        worker0.get_finished()
        worker1.get_finished()
        assert "dstTP#s1" not in worker1._stage3_packed.pending_loads
        engine0.poll_stats.return_value = ([], [], [])
        engine1.poll_stats.return_value = ([], [], [])
        worker0.get_finished(finished_req_ids={"dstTP"})
        worker1.get_finished(finished_req_ids={"dstTP"})
        worker0._stage3_submit_queue.join()
        worker1._stage3_submit_queue.join()
        worker0._stage3_cancel_queue.join()
        worker1._stage3_cancel_queue.join()
        assert ("srcTP#s1", 851) in cancelled0
        assert cancelled1 == []
        assert "dstTP#s1" not in worker1._stage3_submitted_load_metas

        # Unaccepted terminal child cleaned up via get_finished(finished_req_ids):
        # only rank 0 may issue the release-only cancel for the child slice.
        cancelled0.clear()
        cancelled1.clear()
        meta2: Any = TPUConnectorMetadata()
        meta2.reqs_to_load["dstTP2"] = self._load_meta(
            "srcTP2", 860, [80, 81, 82, 83], skip_tokens=0, slice_pages=2
        )
        worker0._submit_stage3_loads(meta2, engine0, synchronous=False)
        worker1._submit_stage3_loads(meta2, engine1, synchronous=False)
        for w in (worker0, worker1):
            w._stage3_controller_accepted.discard("dstTP2#s0")
            w._stage3_terminal_loads.add("dstTP2#s0")
        worker0.get_finished(finished_req_ids={"dstTP2"})
        worker1.get_finished(finished_req_ids={"dstTP2"})
        worker0._stage3_submit_queue.join()
        worker1._stage3_submit_queue.join()
        worker0._stage3_cancel_queue.join()
        worker1._stage3_cancel_queue.join()
        assert ("srcTP2", 860) in cancelled0
        assert cancelled1 == []

    def test_unpacked_consumer_rejects_sliced_and_duplicate_source_conflict(
        self, monkeypatch
    ):
        (
            worker_unp,
            engine_unp,
            facade_unp,
            _packed_none,
            _submitted,
            _ut,
            _ud,
            _ret,
        ) = self._make_consumer(monkeypatch, with_packed=False, slice_pages=2)
        cancelled: list[tuple[str, int]] = []
        facade_unp.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )
        meta_unp: Any = TPUConnectorMetadata()
        meta_unp.reqs_to_load["dstUnp"] = self._load_meta(
            "srcUnp", 900, [1, 2, 3, 4], slice_pages=2
        )
        worker_unp._submit_stage3_loads(meta_unp, engine_unp, synchronous=True)
        assert "dstUnp" in worker_unp._failed_recving
        assert cancelled == [("srcUnp", 900), ("srcUnp#s1", 901)]
        assert not worker_unp._stage3_recv_slices

        # Conflicting duplicate submission with same uuid/num_tokens but different
        # source_req_id must raise ValueError.
        worker_p, engine_p, *_ = self._make_consumer(
            monkeypatch, packed_rows=4, slice_pages=2
        )
        meta1: Any = TPUConnectorMetadata()
        meta1.reqs_to_load["dstDup"] = self._load_meta(
            "srcA", 910, [1, 2, 3, 4], slice_pages=2
        )
        worker_p._submit_stage3_loads(meta1, engine_p, synchronous=False)
        meta2: Any = TPUConnectorMetadata()
        meta2.reqs_to_load["dstDup"] = self._load_meta(
            "srcB", 910, [1, 2, 3, 4], slice_pages=2
        )
        with pytest.raises(ValueError, match="Conflicting duplicate"):
            worker_p._submit_stage3_loads(meta2, engine_p, synchronous=False)

    def test_deferred_submit_child_aborted_while_parked(self, monkeypatch):
        (
            worker,
            engine,
            source_facade,
            packed,
            _submitted_kwargs,
            _ut,
            _ud,
            _ret,
        ) = self._make_consumer(monkeypatch, packed_rows=4, slice_pages=2)
        cancelled: list[tuple[str, int]] = []
        source_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dstDef"] = self._load_meta(
            "srcDef", 950, [10, 11, 12, 13], slice_pages=2
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        # Park child dstDef#s1 in _stage3_pending_submits (as if producer had not
        # registered yet) and abort the base request from the scheduler.
        s1_meta = worker._stage3_submitted_load_metas["dstDef#s1"]
        worker._stage3_controller_accepted.discard("dstDef#s1")
        worker._stage3_pending_submits["dstDef#s1"] = _Stage3PendingSubmit(
            req_meta=s1_meta,
            source_req_id=s1_meta.source_req_id,
            destination_req_id="dstDef#s1",
            uuid=int(s1_meta.uuid),
            num_tokens=int(s1_meta.num_tokens),
            local_blocks=list(s1_meta.local_block_ids),
            dst_controller_address="10.0.0.2:47700",
            dst_units=["dst-unit-0"],
            defer_deadline=time.time() + 30.0,
            first_attempt_s=time.time(),
        )
        engine.poll_stats.return_value = ([], ["srcDef"], [])
        _, done_recv = worker.get_finished(finished_req_ids={"dstDef"})
        worker._stage3_submit_queue.join()
        assert done_recv == {"dstDef"}
        assert "dstDef#s1" not in worker._stage3_pending_submits
        assert ("srcDef#s1", 951) in cancelled
        assert not worker._stage3_recv_slices
        assert not worker._stage3_recv_slice_to_base
        assert packed is not None and packed.rows.num_free == 4

    def test_missing_registration_releases_rows_and_breaks_abba_deadlock(
        self, monkeypatch
    ):
        """Unregistered loads must release target+draft rows and re-queue so a
        registered load queued behind them can drain without AB-BA deadlock."""
        (
            worker,
            engine,
            source_facade,
            packed,
            _submitted_kwargs,
            _ut,
            _ud,
            _ret,
        ) = self._make_consumer(
            monkeypatch, packed_rows=4, slice_pages=2, with_draft=True
        )
        assert packed is not None and packed.draft_rows is not None
        # Restore real async submission path (instead of _inline_dispatch stub).
        monkeypatch.setattr(
            worker,
            "_dispatch_stage3_load_submit",
            TPURaidenConnectorWorker._dispatch_stage3_load_submit.__get__(
                worker, TPURaidenConnectorWorker
            ),
        )
        monkeypatch.setattr(tc, "_STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S", 0.05)

        fake_clock = {"t": 1000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])

        registered_sources: set[str] = {"srcReg", "srcReg#s1"}
        attempts: list[str] = []

        def _start_transfer(**kwargs):
            req_id = kwargs["req_id"]
            attempts.append(req_id)
            if req_id not in registered_sources:
                raise RuntimeError(
                    f"Missing producer block registration for req_id={req_id}"
                )
            return True

        source_facade.start_transfer.side_effect = _start_transfer

        # dstUnreg arrives BEFORE dstReg; dstUnreg fills all 4 rows (2+2).
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dstUnreg"] = self._load_meta(
            "srcUnreg", 1001, [10, 11, 12, 13], slice_pages=2
        )
        meta.reqs_to_load["dstReg"] = self._load_meta(
            "srcReg", 2001, [20, 21, 22, 23], slice_pages=2
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        worker._stage3_submit_queue.join()
        assert set(packed.recv_rows) == {"dstUnreg#s0", "dstUnreg#s1"}
        assert packed.rows.num_free == 0
        # Only tail slice #s0 carries draft SWA KV (1 block for window=512).
        assert packed.draft_rows.num_free == 3

        # Drain outcomes: dstUnreg slices get Missing -> release ALL 4 target +
        # 2 draft rows and re-queue behind dstReg; dstReg immediately dispatches!
        _, done_recv = worker.get_finished()
        worker._stage3_submit_queue.join()
        worker._stage3_cancel_queue.join()
        assert done_recv == set()
        assert not worker._stage3_pending_submits
        assert set(packed.recv_rows) == {"dstReg#s0", "dstReg#s1"}
        assert packed.rows.num_free == 0
        assert {r for r, _, _ in packed.pending_loads} == {
            "dstUnreg#s0",
            "dstUnreg#s1",
        }
        # Drain dstReg acceptance, then complete dstReg natively.
        worker.get_finished()
        assert {"dstReg#s0", "dstReg#s1"} <= worker._stage3_controller_accepted
        engine.poll_stats.return_value = ([], ["srcReg", "srcReg#s1"], [])
        _, done_recv = worker.get_finished()
        assert done_recv == {"dstReg"}
        # Next poll retires dstReg's rows; dstUnreg is still within 50ms backoff.
        engine.poll_stats.return_value = ([], [], [])
        worker.get_finished(finished_req_ids={"dstReg"})
        assert packed.rows.num_free == 4
        assert packed.draft_rows.num_free == 4
        assert not packed.recv_rows

        # Producer now registers srcUnreg (freed by dstReg completing!).
        registered_sources.update({"srcUnreg", "srcUnreg#s1"})
        fake_clock["t"] += 0.06
        worker.get_finished()
        worker._stage3_submit_queue.join()
        assert set(packed.recv_rows) == {"dstUnreg#s0", "dstUnreg#s1"}
        worker.get_finished()
        assert {"dstUnreg#s0", "dstUnreg#s1"} <= worker._stage3_controller_accepted
        engine.poll_stats.return_value = ([], ["srcUnreg", "srcUnreg#s1"], [])
        _, done_recv = worker.get_finished()
        assert done_recv == {"dstUnreg"}
        engine.poll_stats.return_value = ([], [], [])
        worker.get_finished(finished_req_ids={"dstUnreg"})
        assert packed.rows.num_free == 4
        assert packed.draft_rows.num_free == 4
        assert not worker._stage3_packed_retry_state
        assert not worker._stage3_packed_deferred_requeue
        assert not packed._retry_not_before
        assert not packed._retry_deadlines
        assert attempts.count("srcUnreg") == 2
        assert attempts.count("srcReg") == 1

    def test_tp_multi_rank_deferred_requeue_lockstep_and_backoff_skip(
        self, monkeypatch
    ):
        """TP rank 0 and rank 1 must release unarmed rows and re-queue in
        lockstep on deferred_requeue, then skip sleeping retries on rank 0."""
        monkeypatch.setattr(tc, "_STAGE3_REGISTRATION_REATTEMPT_MIN_INTERVAL_S", 0.05)
        fake_clock = {"t": 2000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])

        captured: dict[str, Any] = {}

        def _make_tp_group(rank: int):
            def _bcast(obj, src=0):
                assert src == 0
                if rank == 0:
                    captured["payload"] = obj
                    return obj
                return captured["payload"]

            return SimpleNamespace(
                world_size=2, cpu_group="cpu", broadcast_object=_bcast
            )

        tp_grp0 = _make_tp_group(0)
        tp_grp1 = _make_tp_group(1)
        worker0, *_ = self._make_consumer(
            monkeypatch,
            packed_rows=2,
            slice_pages=0,
            with_draft=False,
            tp_rank=0,
            tp_size=2,
            tp_group=tp_grp0,
        )
        worker1, *_ = self._make_consumer(
            monkeypatch,
            packed_rows=2,
            slice_pages=0,
            with_draft=False,
            tp_rank=1,
            tp_size=2,
            tp_group=tp_grp1,
        )
        forbidden_rows = MagicMock()
        forbidden_rows.take.side_effect = AssertionError("rank 1 called take()")
        forbidden_rows.give.side_effect = AssertionError("rank 1 called give()")
        assert worker0._stage3_packed is not None and worker1._stage3_packed is not None
        worker1._stage3_packed.rows = forbidden_rows

        meta_unreg = self._load_meta("srcU", 301, [1, 2], slice_pages=0)
        meta_ready = self._load_meta("srcR", 302, [3, 4], slice_pages=0)
        for w in (worker0, worker1):
            w._load_block_ids["dstU"] = [1, 2]
            w._load_block_ids["dstR"] = [3, 4]
            w._stage3_submitted_loads["dstU"] = 301
            w._stage3_submitted_loads["dstR"] = 302
            w._stage3_submitted_load_metas["dstU"] = meta_unreg
            w._stage3_submitted_load_metas["dstR"] = meta_ready
            w._stage3_tp_submits.add("dstU")
            w._stage3_inflight_submits.add("dstU")
            assert w._stage3_packed is not None
            w._stage3_packed.recv_rows["dstU"] = (
                worker0._stage3_packed.rows.take(2) if w is worker0 else [0, 1]
            )
            w._stage3_packed.pending_loads.append(("dstR", meta_ready, False))
        assert worker0._stage3_packed.rows.num_free == 0

        # Simulate rank 0 receiving Missing producer block registration.
        pending_u = _Stage3PendingSubmit(
            req_meta=meta_unreg,
            source_req_id="srcU",
            destination_req_id="dstU",
            uuid=301,
            num_tokens=1024,
            local_blocks=[1, 2],
            dst_controller_address="10.0.0.2:47700",
            dst_units=["dst-unit-0", "dst-unit-1"],
            defer_deadline=fake_clock["t"] + 30.0,
            first_attempt_s=fake_clock["t"],
        )
        task_u = tc._Stage3SubmitTask(
            pending=pending_u,
            skip_tokens=0,
            fa_skip_bytes=0,
            source_units=1,
            facade=MagicMock(),
            call_kwargs={},
            retry_inline=False,
        )
        worker0._stage3_submit_outcomes.append(
            tc._Stage3SubmitOutcome(
                task=task_u,
                error=RuntimeError("Missing producer block registration for srcU"),
                submit_ms=0.5,
                attempted_at=fake_clock["t"],
            )
        )
        monkeypatch.setattr(tc, "get_tp_group", lambda: tp_grp0)
        worker0._drain_stage3_submit_outcomes()
        monkeypatch.setattr(tc, "get_tp_group", lambda: tp_grp1)
        worker1._drain_stage3_submit_outcomes()

        assert worker0._stage3_packed.rows.num_free == 2
        for w in (worker0, worker1):
            assert w._stage3_packed is not None
            assert "dstU" not in w._stage3_packed.recv_rows
            assert "dstU" not in w._stage3_tp_submits
            assert "dstU" not in w._stage3_inflight_submits
            assert [r for r, _, _ in w._stage3_packed.pending_loads] == [
                "dstR",
                "dstU",
            ]

        # Now place dstU BEFORE dstR to verify sleeping dstU does not block dstR.
        for w in (worker0, worker1):
            assert w._stage3_packed is not None
            w._stage3_packed.pending_loads.rotate(1)
            assert [r for r, _, _ in w._stage3_packed.pending_loads] == [
                "dstU",
                "dstR",
            ]
        dispatched_r0: list[str] = []
        dispatched_r1: list[str] = []
        monkeypatch.setattr(
            worker0,
            "_dispatch_one_stage3_load",
            lambda **kw: dispatched_r0.append(kw["destination_req_id"]),
        )
        monkeypatch.setattr(
            worker1,
            "_dispatch_one_stage3_load",
            lambda **kw: dispatched_r1.append(kw["destination_req_id"]),
        )
        worker0._drain_stage3_packed_pending_loads()
        worker1._drain_stage3_packed_pending_loads()
        assert dispatched_r0 == ["dstR"]
        assert dispatched_r1 == ["dstR"]
        assert [r for r, _, _ in worker0._stage3_packed.pending_loads] == ["dstU"]
        assert [r for r, _, _ in worker1._stage3_packed.pending_loads] == ["dstU"]

    def test_requeued_load_deadline_expiration_fails_and_cleans_up(self, monkeypatch):
        """A re-queued packed load whose defer_deadline elapses while waiting in
        pending_loads must fail cleanly, cancel producer reg, and leak 0 rows."""
        (
            worker,
            engine,
            source_facade,
            packed,
            _submitted_kwargs,
            _ut,
            _ud,
            _ret,
        ) = self._make_consumer(monkeypatch, packed_rows=2, slice_pages=0)
        assert packed is not None
        monkeypatch.setattr(
            worker,
            "_dispatch_stage3_load_submit",
            TPURaidenConnectorWorker._dispatch_stage3_load_submit.__get__(
                worker, TPURaidenConnectorWorker
            ),
        )
        fake_clock = {"t": 3000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])
        monkeypatch.setattr(
            tc.dist_utils, "get_stage3_registration_wait_s", lambda: 1.0
        )
        source_facade.start_transfer.side_effect = RuntimeError(
            "Missing producer block registration for srcExp"
        )
        cancelled: list[tuple[str, int]] = []
        source_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )

        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dstExp"] = self._load_meta(
            "srcExp", 401, [1, 2], slice_pages=0
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        worker._stage3_submit_queue.join()
        # First poll re-queues dstExp with deadline = 3001.0.
        _, done_recv = worker.get_finished()
        assert done_recv == set()
        assert packed.rows.num_free == 2
        assert [r for r, _, _ in packed.pending_loads] == ["dstExp"]

        # Re-dispatch after backoff: original deadline 3001.0 must carry over
        # rather than resetting to now + wait_s (3001.5).
        fake_clock["t"] = 3000.5
        worker.get_finished()
        worker._stage3_submit_queue.join()
        worker.get_finished()
        assert source_facade.start_transfer.call_count == 2
        assert packed._retry_deadlines["dstExp"] == 3001.0

        # Advance past deadline: next drain expires dstExp directly from pending_loads.
        fake_clock["t"] = 3002.0
        _, done_recv = worker.get_finished()
        worker._stage3_submit_queue.join()
        assert done_recv == {"dstExp"}
        assert "dstExp" in worker._failed_recving
        assert worker.get_block_ids_with_load_errors() == {1, 2}
        assert ("srcExp", 401) in cancelled
        assert packed.rows.num_free == 2
        assert not packed.pending_loads
        assert not packed._retry_deadlines
        assert not worker._stage3_packed_retry_state

    def test_requeued_sliced_child_aborted_while_waiting_in_pending_loads(
        self, monkeypatch
    ):
        """Aborting a sliced base request while a child slice sits in
        pending_loads after Missing-requeue must drop the child with 0 leaks."""
        (
            worker,
            engine,
            source_facade,
            packed,
            _submitted_kwargs,
            _ut,
            _ud,
            _ret,
        ) = self._make_consumer(monkeypatch, packed_rows=4, slice_pages=2)
        assert packed is not None
        monkeypatch.setattr(
            worker,
            "_dispatch_stage3_load_submit",
            TPURaidenConnectorWorker._dispatch_stage3_load_submit.__get__(
                worker, TPURaidenConnectorWorker
            ),
        )
        fake_clock = {"t": 4000.0}
        monkeypatch.setattr(tc.time, "time", lambda: fake_clock["t"])
        cancelled: list[tuple[str, int]] = []
        source_facade.cancel_request_blocks_if_unclaimed.side_effect = (
            lambda req_id, uuid: cancelled.append((req_id, uuid)) or True
        )

        def _start_transfer(**kwargs):
            if kwargs["req_id"] == "srcAbt#s1":
                raise RuntimeError("Missing producer block registration for srcAbt#s1")
            return True

        source_facade.start_transfer.side_effect = _start_transfer
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dstAbt"] = self._load_meta(
            "srcAbt", 501, [10, 11, 12, 13], slice_pages=2
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        worker._stage3_submit_queue.join()
        worker.get_finished()
        assert "dstAbt#s0" in worker._stage3_controller_accepted
        assert [r for r, _, _ in packed.pending_loads] == ["dstAbt#s1"]
        assert packed.rows.num_free == 2

        # Complete #s0 natively while scheduler aborts base dstAbt.
        engine.poll_stats.return_value = ([], ["srcAbt"], [])
        _, done_recv = worker.get_finished(finished_req_ids={"dstAbt"})
        worker._stage3_submit_queue.join()
        assert done_recv == {"dstAbt"}
        assert ("srcAbt#s1", 502) in cancelled
        assert not packed.pending_loads
        assert packed.rows.num_free == 4
        assert not worker._stage3_recv_slices
        assert not worker._stage3_packed_retry_state


class _FakePackEvent:
    def __init__(self, *, retired: bool = False, fail_on_sync: bool = False) -> None:
        self.retired = retired
        self.fail_on_sync = fail_on_sync
        self.sync_calls = 0

    def query(self) -> bool:
        return self.retired

    def synchronize(self) -> None:
        self.sync_calls += 1
        if self.fail_on_sync:
            raise RuntimeError("tpu pack fault")
        self.retired = True


class TestStage3AsyncPackedSends:
    def test_async_pack_fence_fifo_drain_and_duplicate_checks(self):
        """asynchronous=True packs without sync_staging, tracks packing_send_ids
        against replays, and registers in FIFO order once fence events retire."""
        staging = MagicMock(
            pools=["pool0"],
            tensor=SimpleNamespace(device=SimpleNamespace(type="tpu")),
        )
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED, staging=staging, rows=StagingRows(4)
        )
        sync_calls: list[str] = []
        fence_events: list[_FakePackEvent] = []
        ctrl.sync_staging = (  # type: ignore[method-assign]
            lambda: sync_calls.append("sync")
        )

        def _fake_fence() -> _FakePackEvent:
            ev = _FakePackEvent(retired=False)
            fence_events.append(ev)
            return ev

        ctrl.enqueue_staging_pack_fence = _fake_fence  # type: ignore[method-assign]

        ctrl.enqueue_sends(
            reqs_to_send={
                "r1": SendMeta(
                    uuid=10,
                    local_block_ids=[1, 2],
                    num_tokens=1024,
                    expiration_time=9e9,
                ),
                "r2": SendMeta(
                    uuid=20,
                    local_block_ids=[3, 4],
                    num_tokens=1024,
                    expiration_time=9e9,
                ),
            },
            page_tokens=128,
            src_dcp_size=4,
            terminal_sends={},
            registered_sends={},
        )
        registered: list[tuple[str, list[int]]] = []

        def _register_one(req_id, _meta, _ids, src_rows, _spans) -> bool:
            registered.append((req_id, list(src_rows)))
            return True

        ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=4,
            transfer_rank=0,
            transfer_parallelism=1,
            row_bytes=128,
            register_one=_register_one,
            asynchronous=True,
        )
        assert not sync_calls
        assert len(fence_events) == 1
        assert ctrl.has_packing_sends
        assert set(ctrl.packing_send_ids) == {"r1", "r2"}
        assert registered == []
        assert ctrl.rows.num_free == 0

        # Identical replay while packing is ignored; conflicting replay raises.
        ctrl.enqueue_sends(
            reqs_to_send={
                "r1": SendMeta(
                    uuid=10,
                    local_block_ids=[1, 2],
                    num_tokens=1024,
                    expiration_time=9e9,
                )
            },
            page_tokens=128,
            src_dcp_size=4,
            terminal_sends={},
            registered_sends={},
        )
        assert not ctrl.has_pending_sends
        with pytest.raises(ValueError, match="Conflicting duplicate packing"):
            ctrl.enqueue_sends(
                reqs_to_send={
                    "r1": SendMeta(
                        uuid=99,
                        local_block_ids=[1, 2],
                        num_tokens=1024,
                        expiration_time=9e9,
                    )
                },
                page_tokens=128,
                src_dcp_size=4,
                terminal_sends={},
                registered_sends={},
            )

        # Non-blocking drain does nothing while event is unretired.
        assert ctrl.drain_packing_sends(register_one=_register_one, wait=False) == 0
        assert registered == []

        # Once retired, non-blocking drain registers both sends and clears state.
        fence_events[0].retired = True
        assert ctrl.drain_packing_sends(register_one=_register_one, wait=False) == 2
        assert [r for r, _ in registered] == ["r1", "r2"]
        assert not ctrl.has_packing_sends
        assert not ctrl.packing_send_ids
        assert set(ctrl.send_rows) == {"r1", "r2"}
        assert fence_events[0].sync_calls == 1

    def test_async_pack_drain_wait_true_handles_cancel_and_errors(self):
        """wait=True synchronizes unretired events, returns cancelled rows, and
        reclaims rows cleanly when event.synchronize() or register_one fails."""
        staging = MagicMock(
            pools=["pool0"],
            tensor=SimpleNamespace(device=SimpleNamespace(type="tpu")),
        )
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED, staging=staging, rows=StagingRows(4)
        )
        events: list[_FakePackEvent] = []
        ctrl.enqueue_staging_pack_fence = (  # type: ignore[method-assign]
            lambda: events[-1]
        )

        # Batch 1: r_ok registers, r_cancel returns False -> frees its 2 rows.
        events.append(_FakePackEvent(retired=False))
        ctrl.enqueue_sends(
            reqs_to_send={
                "r_ok": SendMeta(
                    uuid=1, local_block_ids=[1, 2], num_tokens=1024, expiration_time=9e9
                ),
                "r_cancel": SendMeta(
                    uuid=2, local_block_ids=[3, 4], num_tokens=1024, expiration_time=9e9
                ),
            },
            page_tokens=128,
            src_dcp_size=4,
            terminal_sends={},
            registered_sends={},
        )
        ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=4,
            transfer_rank=0,
            transfer_parallelism=1,
            row_bytes=128,
            register_one=lambda *_a: True,
            asynchronous=True,
        )
        drained = ctrl.drain_packing_sends(
            register_one=lambda rid, *_a: rid == "r_ok", wait=True
        )
        assert drained == 2
        assert events[0].sync_calls == 1
        assert "r_ok" in ctrl.send_rows
        assert "r_cancel" not in ctrl.send_rows
        assert ctrl.rows.num_free == 2

        # Batch 2: event.synchronize() fails -> rows returned, packing_send_ids cleared.
        events.append(_FakePackEvent(retired=False, fail_on_sync=True))
        ctrl.enqueue_sends(
            reqs_to_send={
                "r_fault": SendMeta(
                    uuid=3, local_block_ids=[5, 6], num_tokens=1024, expiration_time=9e9
                )
            },
            page_tokens=128,
            src_dcp_size=4,
            terminal_sends={},
            registered_sends={},
        )
        ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=4,
            transfer_rank=0,
            transfer_parallelism=1,
            row_bytes=128,
            register_one=lambda *_a: True,
            asynchronous=True,
        )
        assert ctrl.rows.num_free == 0
        with pytest.raises(RuntimeError, match="tpu pack fault"):
            ctrl.drain_packing_sends(register_one=lambda *_a: True, wait=True)
        assert ctrl.rows.num_free == 2
        assert not ctrl.has_packing_sends
        assert not ctrl.packing_send_ids

        # Batch 3: register_one raises on first item -> second item's rows returned.
        ctrl.release_send_rows("r_ok")
        assert ctrl.rows.num_free == 4
        events.append(_FakePackEvent(retired=True))
        ctrl.enqueue_sends(
            reqs_to_send={
                "r_boom": SendMeta(
                    uuid=4, local_block_ids=[7, 8], num_tokens=1024, expiration_time=9e9
                ),
                "r_after": SendMeta(
                    uuid=5,
                    local_block_ids=[9, 10],
                    num_tokens=1024,
                    expiration_time=9e9,
                ),
            },
            page_tokens=128,
            src_dcp_size=4,
            terminal_sends={},
            registered_sends={},
        )
        ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=4,
            transfer_rank=0,
            transfer_parallelism=1,
            row_bytes=128,
            register_one=lambda *_a: True,
            asynchronous=True,
        )

        def _boom_first(rid, *_a) -> bool:
            if rid == "r_boom":
                raise RuntimeError("rpc fail")
            return True

        with pytest.raises(RuntimeError, match="rpc fail"):
            ctrl.drain_packing_sends(register_one=_boom_first, wait=False)
        # r_after's 2 rows returned; r_boom's 2 rows owned by register_one caller.
        assert ctrl.rows.num_free == 2
        assert not ctrl.has_packing_sends

    def test_worker_async_packed_send_wait_for_save_and_nonblocking_kv_sync(
        self, monkeypatch
    ):
        """TPURaidenConnectorWorker uses wait=False kv sync when packed, enqueues
        async packs under async_scheduling, retires them in wait_for_save(), and
        keeps wait=True kv sync when unpacked."""
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "1")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "1")
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 1)

        cfg = minimax_m3_vllm_config(
            is_producer=True, tp_size=1, dcp_size=4, packed_staging_rows=4
        )
        cfg.scheduler_config.async_scheduling = True
        cfg.speculative_config = SimpleNamespace(
            method="dspark", num_speculative_tokens=7
        )
        worker = TPURaidenConnectorWorker(cfg)
        worker.tp_rank = 0
        worker.tp_size = 1
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (128, 128)}
        worker._raiden_work_unit = "prod-unit-0"
        worker._raiden_controller_address = "10.0.0.1:47700"
        facade = MagicMock()
        worker._raiden_controller_facade = facade
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine
        worker._flattened_kv_cache_tensors = (  # type: ignore[method-assign]
            lambda: [torch.zeros(4)]
        )

        staging = MagicMock(
            pools=["pool0"],
            tensor=SimpleNamespace(device=SimpleNamespace(type="tpu")),
        )
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED, staging=staging, rows=StagingRows(4)
        )
        fake_ev = _FakePackEvent(retired=False)
        packed.enqueue_staging_pack_fence = (  # type: ignore[method-assign]
            lambda: fake_ev
        )
        worker._stage3_packed = packed
        assert worker._async_packed_sends_enabled() is True

        sync_waits: list[bool] = []
        monkeypatch.setattr(
            tc,
            "synchronize_tensors",
            lambda _tensors, wait=True: sync_waits.append(bool(wait)),
        )

        meta = TPUConnectorMetadata()
        meta.reqs_to_send["r_async"] = SendMeta(
            uuid=77,
            local_block_ids=[1, 2],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker.process_send_load(meta)
        # Packed sends enqueue deferred KV writes (wait=False) and defer register.
        assert sync_waits == [False]
        assert packed.has_packing_sends
        assert facade.register_request_blocks.call_count == 0

        # Non-blocking poll in get_finished leaves unretired pack queued.
        assert worker.get_finished() == (set(), set())
        assert packed.has_packing_sends
        assert facade.register_request_blocks.call_count == 0

        # TPUConnector.wait_for_save() retires the pre-forward pack fence.
        connector = tc.TPUConnector.__new__(tc.TPUConnector)
        connector.connector_worker = worker
        connector.wait_for_save()
        assert fake_ev.sync_calls == 1
        assert not packed.has_packing_sends
        assert facade.register_request_blocks.call_count == 1
        assert "r_async" in worker._stage3_registered_sends

        # Sync scheduling with packed staging keeps blocking wait=True unchanged.
        cfg.scheduler_config.async_scheduling = False
        sync_waits.clear()
        monkeypatch.setattr(
            worker, "_register_stage3_request_row_spans", lambda _m: None
        )
        worker.process_send_load(meta)
        assert sync_waits == [True]

        # Unpacked sends under async scheduling also keep blocking wait=True.
        cfg.scheduler_config.async_scheduling = True
        worker._stage3_packed = None
        sync_waits.clear()
        worker.process_send_load(meta)
        assert sync_waits == [True]

    def test_cancel_packing_sibling_slice_defers_row_free_until_fence(
        self, monkeypatch
    ):
        """Cancelling a still-packing sibling slice seals it, skips registration,
        and holds its staging rows until the in-flight pack fence retires."""
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "1")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "1")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_SLICE_PAGES", "2")
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 1)

        cfg = minimax_m3_vllm_config(
            is_producer=True, tp_size=1, dcp_size=4, packed_staging_rows=4
        )
        cfg.scheduler_config.async_scheduling = True
        worker = TPURaidenConnectorWorker(cfg)
        worker.tp_rank = 0
        worker.tp_size = 1
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (128, 128)}
        worker._raiden_work_unit = "prod-unit-0"
        worker._raiden_controller_address = "10.0.0.1:47700"
        facade = MagicMock()
        worker._raiden_controller_facade = facade
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine

        staging = MagicMock(
            pools=["pool0"],
            tensor=SimpleNamespace(device=SimpleNamespace(type="tpu")),
        )
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED, staging=staging, rows=StagingRows(4), slice_pages=2
        )
        fake_ev = _FakePackEvent(retired=False)
        packed.enqueue_staging_pack_fence = (  # type: ignore[method-assign]
            lambda: fake_ev
        )
        worker._stage3_packed = packed

        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req_multi"] = SendMeta(
            uuid=900,
            local_block_ids=[1, 2, 3, 4],
            num_tokens=2048,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(meta)
        assert packed.rows.num_free == 0
        assert set(packed.packing_send_ids) == {"req_multi", "req_multi#s1"}

        # Cancel siblings while the pack fence is still unretired.
        worker._cancel_pending_sibling_send_slices("req_multi", facade)
        assert packed.rows.num_free == 0
        assert worker._stage3_send_outcomes["req_multi#s1"] == "cancelled"
        assert facade.cancel_request_blocks_if_unclaimed.call_count == 2

        # Once the pack fence retires, rows return and registration is skipped.
        fake_ev.retired = True
        worker.wait_for_packed_sends()
        assert packed.rows.num_free == 4
        assert not packed.cancelled_packing_send_ids
        assert facade.register_request_blocks.call_count == 0

    def test_cancel_worker_does_not_block_live_stage3_submit(self, monkeypatch):
        """A slow skipped-slice cancel RPC must not stall a live Stage-3 pull
        RPC on TP0's single-threaded submit queue."""
        tp_group = SimpleNamespace(
            world_size=2,
            cpu_group="cpu",
            broadcast_object=lambda obj, src=0: obj,
        )
        monkeypatch.setattr(
            torch.distributed,
            "all_gather_object",
            lambda out, obj, group=None: out.__setitem__(
                slice(None), [obj for _ in out]
            ),
        )
        helper = TestStage3SlicedConsumerLifecycle()
        worker, engine, facade, _packed, _submitted, *_ = helper._make_consumer(
            monkeypatch,
            packed_rows=4,
            slice_pages=2,
            tp_rank=0,
            tp_size=2,
            tp_group=tp_group,
        )
        # Restore the real async submit worker queue (bypassing _make_consumer's
        # _inline_dispatch) so live pulls genuinely ride _stage3_submit_queue.
        monkeypatch.setattr(
            worker,
            "_dispatch_stage3_load_submit",
            TPURaidenConnectorWorker._dispatch_stage3_load_submit.__get__(
                worker, TPURaidenConnectorWorker
            ),
        )
        cancel_entered = threading.Event()
        cancel_release = threading.Event()
        pull_done = threading.Event()
        pulled_ids: list[str] = []

        def _slow_cancel(req_id, uuid):
            del req_id, uuid
            cancel_entered.set()
            assert cancel_release.wait(5.0)
            return True

        def _fast_exec(task):
            pulled_ids.append(task.pending.destination_req_id)
            pull_done.set()
            return tc._Stage3SubmitOutcome(
                task=task,
                error=None,
                submit_ms=0.1,
                attempted_at=time.time(),
            )

        facade.cancel_request_blocks_if_unclaimed.side_effect = _slow_cancel
        monkeypatch.setattr(worker, "_execute_stage3_submit", _fast_exec)

        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dst_blk"] = TestStage3SlicedConsumerLifecycle._load_meta(
            "src_blk", 300, [10, 11], skip_tokens=1024, slice_pages=2
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        assert cancel_entered.wait(2.0)
        try:
            assert pull_done.wait(1.0), "live pull blocked behind cancel RPC"
            assert pulled_ids == ["dst_blk#s0"]
        finally:
            cancel_release.set()
        worker._stage3_submit_queue.join()
        worker._stage3_cancel_queue.join()

    def test_packed_wave_batches_all_gather_object_into_one_collective(
        self, monkeypatch
    ):
        """Dispatching multiple async packed slices in one wave runs a single
        TP readiness all_gather_object and fails only the slice that was not
        ready on all ranks."""
        gather_calls: list[Any] = []

        def _all_gather(out, obj, group=None):
            del group
            gather_calls.append(obj)
            # Rank 0 sends `obj`; simulate rank 1 failing only index 1 when
            # receiving a batched readiness vector.
            if isinstance(obj, list):
                rank1 = list(obj)
                if len(rank1) >= 2:
                    rank1[1] = False
                out[0] = list(obj)
                out[1] = rank1
            else:
                out[:] = [obj for _ in out]

        monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather)
        tp_group = SimpleNamespace(
            world_size=2,
            cpu_group="cpu",
            broadcast_object=lambda obj, src=0: obj,
        )
        helper = TestStage3SlicedConsumerLifecycle()
        worker, engine, _facade, _packed, submitted, *_ = helper._make_consumer(
            monkeypatch,
            packed_rows=6,
            slice_pages=2,
            tp_rank=0,
            tp_size=2,
            tp_group=tp_group,
        )
        meta: Any = TPUConnectorMetadata()
        meta.reqs_to_load["dst_wave"] = TestStage3SlicedConsumerLifecycle._load_meta(
            "src_wave", 400, [10, 11, 12, 13, 14, 15], skip_tokens=0, slice_pages=2
        )
        worker._submit_stage3_loads(meta, engine, synchronous=False)
        worker._stage3_submit_queue.join()
        worker._stage3_cancel_queue.join()

        readiness_gathers = [g for g in gather_calls if isinstance(g, list)]
        assert len(readiness_gathers) == 1
        assert readiness_gathers[0] == [True, True, True]
        assert set(submitted) == {"dst_wave#s0", "dst_wave#s2"}
        assert "dst_wave" in worker._failed_recving


class TestStage3PackedEarlySourceRelease:
    """Tests for S5-A2 early source HBM release on unsliced packed Stage-3 sends."""

    @staticmethod
    def _make_producer(
        monkeypatch,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        dcp_size: int = 4,
        packed_rows: int = 4,
        slice_pages: int = 0,
        async_scheduling: bool = True,
        send_completion: bool = False,
    ):
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", str(tp_size))
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", str(tp_size))
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_SLICE_PAGES", str(slice_pages))
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: tp_rank)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: tp_size)
        monkeypatch.setattr(tc.dist_utils, "get_stage3_status_probe_s", lambda: 0.0)

        cfg = minimax_m3_vllm_config(
            is_producer=True,
            tp_size=tp_size,
            dcp_size=dcp_size,
            packed_staging_rows=packed_rows,
        )
        cfg.kv_transfer_config.kv_role = "kv_producer"
        cfg.scheduler_config.async_scheduling = async_scheduling
        if send_completion:
            cfg.additional_config = {"raiden_pd_send_completion": True}
        worker = TPURaidenConnectorWorker(cfg)
        worker.tp_rank = tp_rank
        worker.tp_size = tp_size
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (128, 128)}
        worker._raiden_work_unit = f"prod-unit-{tp_rank}"
        worker._raiden_controller_address = "10.0.0.1:47700"
        facade = MagicMock()
        worker._raiden_controller_facade = facade
        engine = MagicMock()
        engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = engine

        staging = MagicMock(
            pools=["pool0"],
            tensor=SimpleNamespace(
                device=SimpleNamespace(type="tpu" if async_scheduling else "cpu")
            ),
        )
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=staging,
            rows=StagingRows(packed_rows),
            slice_pages=slice_pages,
        )
        pack_events: list[_FakePackEvent] = []

        def _make_fence() -> _FakePackEvent:
            ev = _FakePackEvent(retired=False)
            pack_events.append(ev)
            return ev

        packed.enqueue_staging_pack_fence = _make_fence  # type: ignore[method-assign]
        packed.sync_staging = lambda: None  # type: ignore[method-assign]
        worker._stage3_packed = packed
        return worker, engine, facade, packed, pack_events, cfg

    @staticmethod
    def _json_events(caplog, event_name: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rec in caplog.records:
            msg = rec.getMessage()
            if event_name not in msg:
                continue
            try:
                payload = json.loads(msg)
            except json.JSONDecodeError:
                continue
            if payload.get("event") == event_name:
                out.append(payload)
        return out

    def test_async_early_release_fence_ordering_telemetry_and_exact_once(
        self, monkeypatch, caplog
    ):
        """Async packed sends release source HBM only after the pack fence retires,
        keep staging rows until native completion, and log sender_complete once."""
        caplog.set_level(logging.INFO, logger=tc.logger.name)
        worker, engine, facade, packed, pack_events, _cfg = self._make_producer(
            monkeypatch, packed_rows=4, async_scheduling=True
        )
        connector = tc.TPUConnector.__new__(tc.TPUConnector)
        connector.connector_worker = worker
        connector.connector_scheduler = None

        meta = TPUConnectorMetadata()
        meta.reqs_to_send["r_early"] = SendMeta(
            uuid=701,
            local_block_ids=[1, 2],
            num_tokens=1024,
            expiration_time=9e9,
        )
        worker.process_send_load(meta)

        # Before pack fence retires: not registered, not reported, live empty.
        assert len(pack_events) == 1
        assert facade.register_request_blocks.call_count == 0
        assert worker.get_finished() == (set(), set())
        assert connector.build_connector_worker_meta() == tc._PackedStage3WirePending(
            live=set()
        )

        # Retire pack fence -> registers, reports early finished_sending, holds rows.
        connector.wait_for_save()
        assert pack_events[0].sync_calls == 1
        assert facade.register_request_blocks.call_count == 1
        reg_events = self._json_events(
            caplog, "raiden_stage3_request_blocks_registered"
        )
        assert len(reg_events) == 1
        assert reg_events[0]["req_id"] == "r_early"
        assert reg_events[0]["source_released"] is True

        assert worker.get_finished() == ({"r_early"}, set())
        assert "r_early" in packed.send_rows
        assert packed.rows.num_free == 2
        assert connector.build_connector_worker_meta() == tc._PackedStage3WirePending(
            live={"r_early"}
        )

        # Idle poll while P2P still in flight: exact-once finished_sending, live kept.
        assert worker.get_finished() == (set(), set())
        assert connector.build_connector_worker_meta() == tc._PackedStage3WirePending(
            live={"r_early"}
        )
        assert packed.rows.num_free == 2

        # Native completion frees staging rows, emits empty non-None snapshot,
        # logs sender_complete once, and does not re-emit finished_sending.
        engine.poll_stats.return_value = (["r_early"], [], [])
        assert worker.get_finished() == (set(), set())
        assert "r_early" not in packed.send_rows
        assert packed.rows.num_free == 4
        assert connector.build_connector_worker_meta() == tc._PackedStage3WirePending(
            live=set()
        )
        done_events = self._json_events(caplog, "raiden_stage3_sender_complete")
        assert len(done_events) == 1
        assert done_events[0]["req_id"] == "r_early"
        assert done_events[0]["uuid"] == 701

        # Replayed native terminal is ignored and never double-logs.
        assert worker.get_finished() == (set(), set())
        assert len(self._json_events(caplog, "raiden_stage3_sender_complete")) == 1

    def test_tp2_skewed_keepalive_aggregator_multiconnector_and_rpc_retry(
        self, monkeypatch, caplog
    ):
        """TP2 skewed pack + wire drain through real KVOutputAggregator and
        TPUMultiConnector keeps has_pending_push_work True until final rank
        finishes P2P cleanup (including across RPC failure retry)."""
        from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
        from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
            MultiKVConnectorWorkerMetadata,
        )
        from vllm.v1.outputs import KVConnectorOutput

        from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
            TPUMultiConnector,
        )

        caplog.set_level(logging.INFO, logger=tc.logger.name)
        w0, eng0, fac0, packed0, _ev0, cfg0 = self._make_producer(
            monkeypatch,
            tp_rank=0,
            tp_size=2,
            dcp_size=2,
            packed_rows=4,
            async_scheduling=True,
        )
        w1, eng1, fac1, packed1, _ev1, _cfg1 = self._make_producer(
            monkeypatch,
            tp_rank=1,
            tp_size=2,
            dcp_size=2,
            packed_rows=4,
            async_scheduling=True,
        )
        monkeypatch.setattr(tc.dist_utils, "get_kv_ips", lambda: "127.0.0.1")
        monkeypatch.setattr(tc.dist_utils, "get_kv_ports", lambda: 9100)
        monkeypatch.setattr(tc.dist_utils, "get_side_channel_port", lambda: "9600")
        monkeypatch.setenv("TPU_RAIDEN_JOB_NAME", "prefill")
        monkeypatch.setenv("TPU_RAIDEN_ENGINE_ID", "0")
        monkeypatch.setenv("TPU_RAIDEN_CONTROLLER_ADDRESS", "10.0.0.1:47700")

        sched = tc.TPURaidenConnectorScheduler(cfg0)
        tpu_sched = tc.TPUConnector.__new__(tc.TPUConnector)
        tpu_sched.connector_scheduler = sched
        tpu_sched.connector_worker = None
        offload_stub = SimpleNamespace(
            has_pending_push_work=lambda: False,
            update_connector_output=lambda _out: None,
            build_connector_worker_meta=lambda: None,
        )
        multi_sched = object.__new__(TPUMultiConnector)
        multi_sched._connectors = [offload_stub, tpu_sched]

        def _make_worker_multi(w):
            c = tc.TPUConnector.__new__(tc.TPUConnector)
            c.connector_worker = w
            c.connector_scheduler = None
            m = object.__new__(TPUMultiConnector)
            m._connectors = [offload_stub, c]
            return c, m

        c0, mw0 = _make_worker_multi(w0)
        c1, mw1 = _make_worker_multi(w1)
        agg = KVOutputAggregator(expected_finished_count=2)

        def _step_aggregate():
            outs = []
            for conn, multi_w in ((c0, mw0), (c1, mw1)):
                ds, dr = conn.get_finished(set())
                outs.append(
                    SimpleNamespace(
                        kv_connector_output=KVConnectorOutput(
                            finished_sending=ds or None,
                            finished_recving=dr or None,
                            kv_connector_worker_meta=multi_w.build_connector_worker_meta(),
                        )
                    )
                )
            merged = agg.aggregate(outs, output_rank=0)
            return merged.kv_connector_output

        def _publish(
            req_id: str, block_ids: list[int], num_tokens: int = 512
        ) -> TPUConnectorMetadata:
            req = SimpleNamespace(
                request_id=req_id,
                num_prompt_tokens=num_tokens,
                num_computed_tokens=num_tokens,
                status=tc.RequestStatus.FINISHED_LENGTH_CAPPED,
                kv_transfer_params={},
            )
            delay, params = sched.request_finished(req, block_ids)
            assert delay is True and params is not None
            return sched.build_connector_meta(None)

        # Seed scheduler dedup entry for r1 via the real scheduler metadata path.
        meta = _publish("r1", [10, 11])
        assert "r1" in sched._stage3_finished_sends
        assert multi_sched.has_pending_push_work() is False
        w0.process_send_load(meta)
        w1.process_send_load(meta)

        # Step 1: only rank 0 finishes packing (1/2); finished_sending not yet emitted.
        w0.wait_for_packed_sends()
        out1 = _step_aggregate()
        assert out1.finished_sending is None
        multi_sched.update_connector_output(out1)
        assert "r1" in sched._stage3_finished_sends
        assert multi_sched.has_pending_push_work() is False

        # Step 2: rank 1 finishes packing (2/2) -> finished_sending={"r1"} frees HBM,
        # while keepalive stays True because staging rows are still live on wire.
        w1.wait_for_packed_sends()
        out2 = _step_aggregate()
        assert out2.finished_sending == {"r1"}
        multi_sched.update_connector_output(out2)
        assert "r1" in sched._stage3_finished_sends
        assert sched._stage3_draining_sends == {"r1"}
        assert multi_sched.has_pending_push_work() is True

        # Step 3: rank 0 finishes P2P, rank 1 still live -> union keeps r1 live.
        eng0.poll_stats.return_value = (["r1"], [], [])
        out3 = _step_aggregate()
        assert out3.finished_sending is None
        assert "r1" not in packed0.send_rows
        assert "r1" in packed1.send_rows
        multi_sched.update_connector_output(out3)
        assert "r1" in sched._stage3_finished_sends
        assert multi_sched.has_pending_push_work() is True

        # Step 4: rank 1 finishes P2P -> empty snapshot survives MultiConnector +
        # KVOutputAggregator and clears dedup & keepalive.
        eng0.poll_stats.return_value = ([], [], [])
        eng1.poll_stats.return_value = (["r1"], [], [])
        out4 = _step_aggregate()
        assert out4.kv_connector_worker_meta == MultiKVConnectorWorkerMetadata(
            metadata=(None, tc._PackedStage3WirePending(live=set()))
        )
        assert "r1" not in packed1.send_rows
        multi_sched.update_connector_output(out4)
        assert "r1" not in sched._stage3_finished_sends
        assert sched._stage3_draining_sends == set()
        assert multi_sched.has_pending_push_work() is False

        # Same-step early+wire completion driven through real workers immediately
        # retires _stage3_finished_sends without entering keepalive.
        meta_same = _publish("r_same", [12, 13])
        w0.process_send_load(meta_same)
        w1.process_send_load(meta_same)
        w0.wait_for_packed_sends()
        w1.wait_for_packed_sends()
        eng0.poll_stats.return_value = (["r_same"], [], [])
        eng1.poll_stats.return_value = (["r_same"], [], [])
        out_same = _step_aggregate()
        assert out_same.finished_sending == {"r_same"}
        assert out_same.kv_connector_worker_meta == MultiKVConnectorWorkerMetadata(
            metadata=(None, tc._PackedStage3WirePending(live=set()))
        )
        multi_sched.update_connector_output(out_same)
        assert "r_same" not in sched._stage3_finished_sends
        assert multi_sched.has_pending_push_work() is False

        # Already-cancelled registration driven through real workers immediately
        # retires _stage3_finished_sends without entering keepalive.
        eng0.poll_stats.return_value = ([], [], [])
        eng1.poll_stats.return_value = ([], [], [])
        cancel_err = RuntimeError("Request block registration was cancelled")
        fac0.register_request_blocks.side_effect = cancel_err
        fac1.register_request_blocks.side_effect = cancel_err
        meta_cancel = _publish("r_acancel", [14, 15])
        w0.process_send_load(meta_cancel)
        w1.process_send_load(meta_cancel)
        w0.wait_for_packed_sends()
        w1.wait_for_packed_sends()
        fac0.register_request_blocks.side_effect = None
        fac1.register_request_blocks.side_effect = None
        out_cancel = _step_aggregate()
        assert out_cancel.finished_sending == {"r_acancel"}
        multi_sched.update_connector_output(out_cancel)
        assert "r_acancel" not in sched._stage3_finished_sends
        assert multi_sched.has_pending_push_work() is False

        # complete_request_blocks RPC failure retry keeps r_rpc live in
        # worker_meta and logs raiden_stage3_sender_complete only once.
        caplog.clear()
        meta_rpc = _publish("r_rpc", [20, 21])
        w0.process_send_load(meta_rpc)
        w0.wait_for_packed_sends()
        assert w0.get_finished() == ({"r_rpc"}, set())
        fac0.complete_request_blocks.side_effect = RuntimeError("rpc transient")
        eng0.poll_stats.return_value = (["r_rpc"], [], [])
        with pytest.raises(RuntimeError, match="rpc transient"):
            w0.get_finished()
        assert c0.build_connector_worker_meta() == tc._PackedStage3WirePending(
            live={"r_rpc"}
        )
        assert len(self._json_events(caplog, "raiden_stage3_sender_complete")) == 1

        # Retry succeeds -> clears live without duplicate sender_complete log.
        fac0.complete_request_blocks.side_effect = None
        assert w0.get_finished() == (set(), set())
        assert c0.build_connector_worker_meta() == tc._PackedStage3WirePending(
            live=set()
        )
        assert len(self._json_events(caplog, "raiden_stage3_sender_complete")) == 1

        # Staging overflow -> pending_send_pages propagated across TP ranks via
        # KVOutputAggregator and TPUMultiConnector, then drops to 0 on drain.
        meta_fill = _publish("r_fill", [30, 31, 32, 33], num_tokens=1024)
        w0.process_send_load(meta_fill)
        w1.process_send_load(meta_fill)
        w0.wait_for_packed_sends()
        w1.wait_for_packed_sends()
        out_fill = _step_aggregate()
        multi_sched.update_connector_output(out_fill)
        assert multi_sched.stage3_pending_send_pages() == 0

        meta_over = _publish("r_over", [40, 41, 42], num_tokens=768)
        w0.process_send_load(meta_over)
        w1.process_send_load(meta_over)
        w0.wait_for_packed_sends()
        w1.wait_for_packed_sends()
        out_over = _step_aggregate()
        assert out_over.kv_connector_worker_meta == MultiKVConnectorWorkerMetadata(
            metadata=(
                None,
                tc._PackedStage3WirePending(live={"r_fill"}, pending_send_pages=3),
            )
        )
        multi_sched.update_connector_output(out_over)
        assert multi_sched.stage3_pending_send_pages() == 3

        # Freeing r_fill drains r_over into staging -> pending_send_pages == 0.
        eng0.poll_stats.return_value = (["r_fill"], [], [])
        eng1.poll_stats.return_value = (["r_fill"], [], [])
        out_drain = _step_aggregate()
        multi_sched.update_connector_output(out_drain)
        assert multi_sched.stage3_pending_send_pages() == 0
        eng0.poll_stats.return_value = (["r_over"], [], [])
        eng1.poll_stats.return_value = (["r_over"], [], [])
        multi_sched.update_connector_output(_step_aggregate())
        assert multi_sched.stage3_pending_send_pages() == 0

    def test_exclusion_gates_block_early_release(self, monkeypatch):
        """Early release stays disabled for send_completion and slice_pages > 0,
        and packed staging fails fast on unsupported register_ahead metadata."""
        from vllm_torchtpu.distributed.kv_transfer.raiden_pd_completion import (
            RaidenSendOutcome,
        )

        # Gate A: send_completion_enabled -> no early release, emits RaidenSendResults.
        w_sc, eng_sc, _fac_sc, _p_sc, _ev_sc, _cfg_sc = self._make_producer(
            monkeypatch, packed_rows=4, async_scheduling=True, send_completion=True
        )
        c_sc = tc.TPUConnector.__new__(tc.TPUConnector)
        c_sc.connector_worker = w_sc
        c_sc.connector_scheduler = None
        m_sc = TPUConnectorMetadata()
        m_sc.reqs_to_send["r_sc"] = SendMeta(
            uuid=801, local_block_ids=[1, 2], num_tokens=1024, expiration_time=9e9
        )
        w_sc.process_send_load(m_sc)
        w_sc.wait_for_packed_sends()
        assert w_sc.get_finished() == (set(), set())
        assert c_sc.build_connector_worker_meta() is None
        eng_sc.poll_stats.return_value = (["r_sc"], [], [])
        assert w_sc.get_finished() == ({"r_sc"}, set())
        res_sc = c_sc.build_connector_worker_meta()
        assert isinstance(res_sc, tc.RaidenSendResults)
        assert res_sc.outcomes == {"r_sc": RaidenSendOutcome.SUCCESS}

        # Gate B: slice_pages > 0 -> disabled even for a short 1-slice request.
        w_sl, eng_sl, _fac_sl, _p_sl, _ev_sl, _cfg_sl = self._make_producer(
            monkeypatch, packed_rows=4, slice_pages=2, async_scheduling=True
        )
        m_sl = TPUConnectorMetadata()
        m_sl.reqs_to_send["r_short"] = SendMeta(
            uuid=802, local_block_ids=[3], num_tokens=512, expiration_time=9e9
        )
        w_sl.process_send_load(m_sl)
        w_sl.wait_for_packed_sends()
        assert w_sl.get_finished() == (set(), set())
        assert w_sl.take_worker_meta() is None
        eng_sl.poll_stats.return_value = (["r_short"], [], [])
        assert w_sl.get_finished() == ({"r_short"}, set())

        # Gate C: register_ahead fails fast under packed staging.
        w_ah, *_ = self._make_producer(
            monkeypatch, packed_rows=4, slice_pages=0, async_scheduling=False
        )
        m_ah = TPUConnectorMetadata()
        m_ah.reqs_to_send["r_ahead"] = SendMeta(
            uuid=803,
            local_block_ids=[4, 5],
            num_tokens=1024,
            expiration_time=9e9,
            registered_ahead=True,
        )
        with pytest.raises(NotImplementedError, match="register-ahead"):
            w_ah.process_send_load(m_ah)

    def test_sync_backpressure_early_releases_only_packed_sends(self, monkeypatch):
        """Sync packed sends early-release only requests that fit in staging;
        queued sends wait until staging rows free and then report once."""
        w, eng, _fac, packed, _ev, _cfg = self._make_producer(
            monkeypatch, packed_rows=4, slice_pages=0, async_scheduling=False
        )
        meta = TPUConnectorMetadata()
        meta.reqs_to_send["req1"] = SendMeta(
            uuid=901, local_block_ids=[1, 2, 3], num_tokens=1536, expiration_time=9e9
        )
        meta.reqs_to_send["req2"] = SendMeta(
            uuid=902, local_block_ids=[4, 5], num_tokens=1024, expiration_time=9e9
        )
        w.process_send_load(meta)

        # req1 packed & early-released; req2 queued in pending_sends (NOT reported).
        assert list(packed.pending_send_ids) == ["req2"]
        assert w.get_finished() == ({"req1"}, set())
        assert w.take_worker_meta() == tc._PackedStage3WirePending(
            live={"req1"}, pending_send_pages=2
        )

        # Native terminal for req1 frees rows -> drains & early-releases req2 once.
        eng.poll_stats.return_value = (["req1"], [], [])
        assert w.get_finished() == ({"req2"}, set())
        assert "req1" not in packed.send_rows
        assert "req2" in packed.send_rows
        assert w.take_worker_meta() == tc._PackedStage3WirePending(live={"req2"})

        # Native terminal for req2 frees rows and emits empty snapshot.
        eng.poll_stats.return_value = (["req2"], [], [])
        assert w.get_finished() == (set(), set())
        assert packed.rows.num_free == 4
        assert w.take_worker_meta() == tc._PackedStage3WirePending(live=set())


def _shm_gather_tp2_worker(rank: int, port: int, result_queue: Any) -> None:
    """Subprocess entry point for real TP2 POSIX SHM all_gather_objects test."""
    import os

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.distributed.init_process_group(backend="gloo", rank=rank, world_size=2)
    try:
        from vllm.distributed.device_communicators.shm_broadcast import (
            MessageQueue,
        )
        from vllm.distributed.parallel_state import GroupCoordinator

        pg = torch.distributed.new_group([0, 1], backend="gloo")
        coord = GroupCoordinator.__new__(GroupCoordinator)
        coord.rank = rank
        coord.ranks = [0, 1]
        coord.world_size = 2
        coord.rank_in_group = rank
        coord.cpu_group = pg
        coord.device_group = pg
        coord.use_device_communicator = False
        coord.device_communicator = None
        coord.use_message_queue_broadcaster = True
        coord.mq_broadcaster = MessageQueue.create_from_process_group(
            pg, 262144, 4, writer_rank=0
        )

        staging = MagicMock(pools=["p0"])
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=staging,
            rows=StagingRows(4),
        )
        first = ctrl.all_gather_objects(coord, [True, rank == 0])
        assert ctrl._all_gather._state is not None
        assert not ctrl._all_gather._disabled

        # Poison Gloo all_gather_object after init to prove steady-state calls
        # ride POSIX SHM rings + mq_broadcaster with zero Gloo traffic.
        orig_gloo = torch.distributed.all_gather_object

        def _forbid_gloo(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("steady-state all_gather_objects touched Gloo")

        torch.distributed.all_gather_object = _forbid_gloo  # type: ignore[assignment]
        try:
            second = ctrl.all_gather_objects(coord, {f"req_r{rank}": rank == 1})
        finally:
            torch.distributed.all_gather_object = orig_gloo  # type: ignore[assignment]

        result_queue.put(("ok", rank, first, second))
    except BaseException as exc:  # pylint: disable=broad-except
        result_queue.put(("err", rank, repr(exc), None))
        raise
    finally:
        torch.distributed.destroy_process_group()


class TestStage3Wave3BFastPath:
    """Unit tests for Wave 3B-1 Stage-3 Decode fast path & 2-lane producer."""

    def test_shm_all_gather_objects_same_node_tp2(self):
        """Same-node TP2 workers initialize POSIX SHM gather rings once and
        exchange readiness vectors and retirement deltas without Gloo TCP."""
        import socket

        import torch.multiprocessing as mp

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        ctx = mp.get_context("spawn")
        result_queue = ctx.Queue()
        procs = [
            ctx.Process(
                target=_shm_gather_tp2_worker,
                args=(rank, port, result_queue),
            )
            for rank in range(2)
        ]
        for proc in procs:
            proc.start()
        results: dict[int, tuple[Any, Any]] = {}
        try:
            for _ in range(2):
                status, rank, first, second = result_queue.get(timeout=30.0)
                assert status == "ok", f"rank {rank} worker failed: {first}"
                results[rank] = (first, second)
        finally:
            for proc in procs:
                proc.join(timeout=15.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5.0)

        assert all(proc.exitcode == 0 for proc in procs)
        expected_first = [[True, True], [True, False]]
        expected_second = [{"req_r0": False}, {"req_r1": True}]
        assert results[0] == (expected_first, expected_second)
        assert results[1] == (expected_first, expected_second)

    def test_shm_all_gather_objects_multihost_and_init_error_fallback(
        self, monkeypatch
    ):
        """Multi-host groups and follower SHM allocation failures fall back
        symmetrically to torch.distributed.all_gather_object."""
        from vllm.distributed import parallel_state
        from vllm.distributed.device_communicators import shm_broadcast

        class _FakePG(torch.distributed.ProcessGroup):
            def __init__(self) -> None:
                pass

        def _make_coord(rank: int) -> Any:
            coord = parallel_state.GroupCoordinator.__new__(
                parallel_state.GroupCoordinator
            )
            coord.world_size = 2
            coord.rank_in_group = rank
            coord.cpu_group = _FakePG()
            coord.mq_broadcaster = object()
            return coord

        # Case A: multi-host (in_the_same_node_as reports a remote rank).
        gloo_calls: list[Any] = []

        def _fake_gloo_a(out: list[Any], obj: Any, group: Any = None) -> None:
            del group
            gloo_calls.append(obj)
            out[:] = [obj, obj]

        monkeypatch.setattr(
            parallel_state,
            "in_the_same_node_as",
            lambda pg, source_rank=0: [True, False],
        )
        monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_gloo_a)
        ctrl_a = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(4),
        )
        out_a = ctrl_a.all_gather_objects(_make_coord(0), {"a": True})
        assert out_a == [{"a": True}, {"a": True}]
        assert ctrl_a._all_gather._disabled is True
        assert ctrl_a._all_gather._state is None
        assert gloo_calls == [{"a": True}]

        # Case B: follower MessageQueue init raises -> symmetric fallback.
        monkeypatch.setattr(
            parallel_state,
            "in_the_same_node_as",
            lambda pg, source_rank=0: [True, True],
        )

        def _fail_mq(*args: Any, **kwargs: Any) -> Any:
            raise RuntimeError("simulated /dev/shm exhaustion")

        monkeypatch.setattr(shm_broadcast, "MessageQueue", _fail_mq)
        gloo_calls_b: list[Any] = []

        def _fake_gloo_b(out: list[Any], obj: Any, group: Any = None) -> None:
            del group
            gloo_calls_b.append(obj)
            if obj is None:
                out[:] = [None, None]
            else:
                out[:] = [obj, obj]

        monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_gloo_b)
        ctrl_b = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(4),
        )
        out_b = ctrl_b.all_gather_objects(_make_coord(1), [True])
        assert out_b == [[True], [True]]
        assert ctrl_b._all_gather._disabled is True
        assert ctrl_b._all_gather._state is None
        # First call exchanges failed handles ([None, None]); second does data.
        assert gloo_calls_b == [None, [True]]

        # Case C: rank-0 create_from_handle raises -> ready_flags[0] is False,
        # symmetric fallback without wait_until_ready() hang.
        class _FakeMQFailAttach:
            @staticmethod
            def create_from_handle(handle: Any, rank: int) -> Any:
                del handle, rank
                raise OSError("EMFILE opening ZMQ socket")

        monkeypatch.setattr(shm_broadcast, "MessageQueue", _FakeMQFailAttach)
        gloo_calls_c: list[Any] = []

        def _fake_gloo_c(out: list[Any], obj: Any, group: Any = None) -> None:
            del group
            gloo_calls_c.append(obj)
            if obj is None:
                out[:] = [None, "fake_handle"]
            elif isinstance(obj, bool):
                out[:] = [obj, True]
            else:
                out[:] = [obj, obj]

        monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_gloo_c)
        ctrl_c = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(4),
        )
        out_c = ctrl_c.all_gather_objects(_make_coord(0), {"c": 1})
        assert out_c == [{"c": 1}, {"c": 1}]
        assert ctrl_c._all_gather._disabled is True
        assert gloo_calls_c == [None, False, {"c": 1}]

        # Case D: rank-0 attach gets ShmRingBuffer missing shared_memory
        # (swallowed FileNotFoundError) -> fails before wait_until_ready().
        class _FakeMQMissingShm:
            @staticmethod
            def create_from_handle(handle: Any, rank: int) -> Any:
                del handle, rank
                return SimpleNamespace(buffer=SimpleNamespace())

        monkeypatch.setattr(shm_broadcast, "MessageQueue", _FakeMQMissingShm)
        gloo_calls_d: list[Any] = []

        def _fake_gloo_d(out: list[Any], obj: Any, group: Any = None) -> None:
            del group
            gloo_calls_d.append(obj)
            if obj is None:
                out[:] = [None, "fake_handle"]
            elif isinstance(obj, bool):
                out[:] = [obj, True]
            else:
                out[:] = [obj, obj]

        monkeypatch.setattr(torch.distributed, "all_gather_object", _fake_gloo_d)
        ctrl_d = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(4),
        )
        out_d = ctrl_d.all_gather_objects(_make_coord(0), {"d": 2})
        assert out_d == [{"d": 2}, {"d": 2}]
        assert ctrl_d._all_gather._disabled is True
        assert gloo_calls_d == [None, False, {"d": 2}]

    def test_follower_lightweight_validation_and_single_rank_veto(self, monkeypatch):
        """Sharded-consumer followers skip RPC staging on 1-item and multi-item
        async waves while still catching local validation errors and honoring
        leader vetoes."""
        gather_payloads: list[Any] = []
        leader_veto_index: dict[str, int | None] = {"idx": None}

        def _all_gather(out: list[Any], obj: Any, group: Any = None) -> None:
            del group
            gather_payloads.append(obj)
            if isinstance(obj, list):
                leader = [True] * len(obj)
                if leader_veto_index["idx"] is not None:
                    leader[leader_veto_index["idx"]] = False
                out[0] = leader
                out[1] = list(obj)
            else:
                out[0] = leader_veto_index["idx"] is None
                out[1] = obj

        monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather)
        tp_group = SimpleNamespace(
            world_size=2,
            cpu_group="cpu",
            broadcast_object=lambda obj, src=0: obj,
        )
        helper = TestStage3SlicedConsumerLifecycle()
        worker, _engine, _facade, _packed, _submitted, *_ = helper._make_consumer(
            monkeypatch,
            packed_rows=8,
            slice_pages=2,
            tp_rank=1,
            tp_size=2,
            tp_group=tp_group,
        )

        # Ensure follower NEVER touches leader-only RPC/RaidenId staging.
        def _forbid(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("follower must not stage RPC submit tasks")

        monkeypatch.setattr(worker, "_new_raiden_id", _forbid)
        monkeypatch.setattr(worker, "_new_raiden_controller_facade", _forbid)
        monkeypatch.setattr(worker, "_stage_stage3_submit_task", _forbid)
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "1")

        # 1) Single-item wave: valid load succeeds on follower without staging.
        meta_ok = helper._load_meta("src_ok", 10, [0, 1], slice_pages=2)
        worker._load_block_ids["dst_ok"] = [0, 1]
        assert _packed is not None
        _packed.draft_recv_rows["dst_ok"] = [0]
        worker._dispatch_stage3_packed_wave(
            wave=[("dst_ok", meta_ok, [0, 1], False)],
            dst_controller_address="10.0.0.2:47700",
            tp_group=tp_group,
        )
        assert "dst_ok" in worker._stage3_tp_submits
        assert "dst_ok" in worker._stage3_inflight_submits
        assert "dst_ok" not in worker._failed_recving

        # 2) Single-item wave: follower detects mismatched parallelism -> veto.
        meta_bad_p = helper._load_meta("src_badp", 11, [2, 3], slice_pages=2)
        meta_bad_p.src_parallelism = 99
        worker._load_block_ids["dst_badp"] = [2, 3]
        _packed.draft_recv_rows["dst_badp"] = [0]
        worker._dispatch_stage3_packed_wave(
            wave=[("dst_badp", meta_bad_p, [2, 3], False)],
            dst_controller_address="10.0.0.2:47700",
            tp_group=tp_group,
        )
        assert gather_payloads[-1] is False
        assert "dst_badp" in worker._failed_recving
        assert "dst_badp" not in worker._stage3_tp_submits

        # 3) Multi-item wave: item 0 healthy, item 1 follower-invalid (empty
        #    controller address), item 2 leader-vetoed -> only item 0 submits.
        m0 = helper._load_meta("src_w0", 20, [0, 1], slice_pages=2)
        m1 = helper._load_meta("src_w1", 21, [2, 3], slice_pages=2)
        m1.src_controller_address = "   "
        m2 = helper._load_meta("src_w2", 22, [4, 5], slice_pages=2)
        for req_id, blks in (
            ("dst_w0", [0, 1]),
            ("dst_w1", [2, 3]),
            ("dst_w2", [4, 5]),
        ):
            worker._load_block_ids[req_id] = blks
            _packed.draft_recv_rows[req_id] = [0]
        leader_veto_index["idx"] = 2
        worker._dispatch_stage3_packed_wave(
            wave=[
                ("dst_w0", m0, [0, 1], False),
                ("dst_w1", m1, [2, 3], False),
                ("dst_w2", m2, [4, 5], False),
            ],
            dst_controller_address="10.0.0.2:47700",
            tp_group=tp_group,
        )
        assert gather_payloads[-1] == [True, False, True]
        assert "dst_w0" in worker._stage3_tp_submits
        assert "dst_w1" in worker._failed_recving
        assert "dst_w2" in worker._failed_recving
        assert "dst_w1" not in worker._stage3_tp_submits
        assert "dst_w2" not in worker._stage3_tp_submits

        # 4) Follower catches draft_recv_rows mismatch and GDN state mismatch.
        leader_veto_index["idx"] = None
        meta_draft = helper._load_meta("src_dr", 30, [0, 1], slice_pages=2)
        worker._load_block_ids["dst_dr"] = [0, 1]
        _packed.draft_recv_rows["dst_dr"] = [0, 1]  # expected 1, got 2
        worker._dispatch_stage3_packed_wave(
            wave=[("dst_dr", meta_draft, [0, 1], False)],
            dst_controller_address="10.0.0.2:47700",
            tp_group=tp_group,
        )
        assert gather_payloads[-1] is False
        assert "dst_dr" in worker._failed_recving

        worker._stage3_state_group_count = 1
        monkeypatch.setattr(
            worker, "_stage3_state_registration_tags", lambda: [("gdn0", 0)]
        )
        meta_gdn = helper._load_meta("src_gdn", 31, [0, 1], slice_pages=2)
        meta_gdn.mamba_state_block_ids = []
        worker._load_block_ids["dst_gdn"] = [0, 1]
        _packed.draft_recv_rows["dst_gdn"] = [0]
        worker._dispatch_stage3_packed_wave(
            wave=[("dst_gdn", meta_gdn, [0, 1], False)],
            dst_controller_address="10.0.0.2:47700",
            tp_group=tp_group,
        )
        assert gather_payloads[-1] is False
        assert "dst_gdn" in worker._failed_recving

        # Exercise the GDN ordinal validation loop (valid length, bad ordinal value).
        meta_gdn_bad = helper._load_meta("src_gdn2", 32, [0, 1], slice_pages=2)
        meta_gdn_bad.mamba_state_block_ids = ["not_an_int"]
        worker._load_block_ids["dst_gdn2"] = [0, 1]
        _packed.draft_recv_rows["dst_gdn2"] = [0]
        worker._dispatch_stage3_packed_wave(
            wave=[("dst_gdn2", meta_gdn_bad, [0, 1], False)],
            dst_controller_address="10.0.0.2:47700",
            tp_group=tp_group,
        )
        assert gather_payloads[-1] is False
        assert "dst_gdn2" in worker._failed_recving

    def test_packed_retry_backoff_deadline_clamp_and_cycle_break(self, monkeypatch):
        """Packed retries use capped exponential backoff (50 -> 100 -> 200 ms),
        clamp to 50 ms near defer_deadline, clear pending.task on all exits,
        and strip exception tracebacks in _execute_stage3_submit."""
        helper = TestStage3SlicedConsumerLifecycle()
        worker, _engine, facade, packed, *_ = helper._make_consumer(
            monkeypatch,
            packed_rows=4,
            slice_pages=0,
            tp_rank=0,
            tp_size=1,
            tp_group=None,
        )
        monkeypatch.setattr(
            tc.dist_utils, "get_stage3_registration_wait_s", lambda: 10.0
        )

        # Verify _execute_stage3_submit strips exc.__traceback__.
        facade.start_transfer.side_effect = RuntimeError(
            "Missing producer block registration for req_id=src_bo"
        )
        req_meta = helper._load_meta("src_bo", 77, [0, 1], slice_pages=0)
        worker._load_block_ids["dst_bo"] = [0, 1]
        worker._stage3_submitted_loads["dst_bo"] = 77
        assert packed is not None
        packed.draft_recv_rows["dst_bo"] = [0]
        pending0 = worker._build_stage3_pending_submit(
            destination_req_id="dst_bo",
            req_meta=req_meta,
            dst_transfer_blocks=[0, 1],
            dst_controller_address="10.0.0.2:47700",
            tp_group=None,
            synchronous=False,
        )
        task0 = worker._stage_stage3_submit_task(pending0, False)
        assert task0 is not None
        outcome0 = worker._execute_stage3_submit(task0)
        assert outcome0.error is not None
        assert outcome0.error.__traceback__ is None

        # Step through retries 0 -> 1 -> 2 -> 3 verifying 50, 100, 200, 200 ms
        # and then deadline clamp back to 50 ms.
        expected_backoffs = [0.05, 0.10, 0.20, 0.20]
        base_t = time.time()
        for step, expected_s in enumerate(expected_backoffs):
            dst_rows = packed.rows.take(2)
            assert dst_rows is not None
            packed.recv_rows["dst_bo"] = dst_rows
            assert packed.draft_rows is not None
            draft_rows = packed.draft_rows.take(1)
            assert draft_rows is not None
            packed.draft_recv_rows["dst_bo"] = draft_rows
            pending = worker._build_stage3_pending_submit(
                destination_req_id="dst_bo",
                req_meta=req_meta,
                dst_transfer_blocks=dst_rows,
                dst_controller_address="10.0.0.2:47700",
                tp_group=None,
                synchronous=False,
            )
            assert pending.retry_count == step
            pending.defer_deadline = base_t + 5.0
            pending.task = worker._stage_stage3_submit_task(pending, False)
            assert pending.task is not None
            outcome = tc._Stage3SubmitOutcome(
                task=pending.task,
                error=RuntimeError("Missing producer block registration"),
                submit_ms=0.1,
                attempted_at=base_t,
            )
            worker._apply_stage3_submit_outcome(outcome)
            assert pending.task is None
            assert packed._retry_not_before["dst_bo"] == pytest.approx(
                base_t + expected_s, rel=0, abs=1e-6
            )
            assert worker._stage3_packed_retry_state["dst_bo"][3] == step + 1
            packed.pending_loads.clear()

        # Near deadline (attempted_at + 0.20 >= defer_deadline): clamp to 0.05s.
        dst_rows = packed.rows.take(2)
        assert dst_rows is not None
        packed.recv_rows["dst_bo"] = dst_rows
        assert packed.draft_rows is not None
        draft_rows = packed.draft_rows.take(1)
        assert draft_rows is not None
        packed.draft_recv_rows["dst_bo"] = draft_rows
        pending_clamp = worker._build_stage3_pending_submit(
            destination_req_id="dst_bo",
            req_meta=req_meta,
            dst_transfer_blocks=dst_rows,
            dst_controller_address="10.0.0.2:47700",
            tp_group=None,
            synchronous=False,
        )
        assert pending_clamp.retry_count == 4
        pending_clamp.defer_deadline = base_t + 0.15
        pending_clamp.task = worker._stage_stage3_submit_task(pending_clamp, False)
        assert pending_clamp.task is not None
        worker._apply_stage3_submit_outcome(
            tc._Stage3SubmitOutcome(
                task=pending_clamp.task,
                error=RuntimeError("Missing producer block registration"),
                submit_ms=0.1,
                attempted_at=base_t,
            )
        )
        assert pending_clamp.task is None
        assert packed._retry_not_before["dst_bo"] == pytest.approx(
            base_t + 0.05, rel=0, abs=1e-6
        )
        packed.pending_loads.clear()

        # Packed retry max-interval env knob caps backoff (e.g. 0.05s) and
        # falls back to 0.20s when <= 0; values > 0.20s grow exponentially up
        # to the configured cap.
        for env_val, expected_seq in (
            ("0.01", [0.05, 0.05, 0.05]),
            ("0.05", [0.05, 0.05, 0.05]),
            ("0", [0.05, 0.10, 0.20]),
            ("0.40", [0.05, 0.10, 0.20, 0.40]),
        ):
            monkeypatch.setenv("TPU_RAIDEN_STAGE3_PACKED_RETRY_MAX_INTERVAL_S", env_val)
            req_key = f"dst_bo_{env_val}"
            worker._load_block_ids[req_key] = [0, 1]
            worker._stage3_submitted_loads[req_key] = 77
            worker._stage3_packed_retry_state.pop(req_key, None)
            for step, exp_s in enumerate(expected_seq):
                dst_rows = packed.rows.take(2)
                assert dst_rows is not None
                packed.recv_rows[req_key] = dst_rows
                assert packed.draft_rows is not None
                draft_rows = packed.draft_rows.take(1)
                assert draft_rows is not None
                packed.draft_recv_rows[req_key] = draft_rows
                pend = worker._build_stage3_pending_submit(
                    destination_req_id=req_key,
                    req_meta=req_meta,
                    dst_transfer_blocks=dst_rows,
                    dst_controller_address="10.0.0.2:47700",
                    tp_group=None,
                    synchronous=False,
                )
                assert pend.retry_count == step
                pend.defer_deadline = base_t + 5.0
                pend.task = worker._stage_stage3_submit_task(pend, False)
                assert pend.task is not None
                worker._apply_stage3_submit_outcome(
                    tc._Stage3SubmitOutcome(
                        task=pend.task,
                        error=RuntimeError("Missing producer block registration"),
                        submit_ms=0.1,
                        attempted_at=base_t,
                    )
                )
                assert packed._retry_not_before[req_key] == pytest.approx(
                    base_t + exp_s, rel=0, abs=1e-6
                )
                packed.pending_loads.clear()
        monkeypatch.delenv(
            "TPU_RAIDEN_STAGE3_PACKED_RETRY_MAX_INTERVAL_S", raising=False
        )

        # Success path also breaks pending.task reference cycle.
        packed.draft_recv_rows["dst_bo"] = [0]
        pending_ok = worker._build_stage3_pending_submit(
            destination_req_id="dst_bo",
            req_meta=req_meta,
            dst_transfer_blocks=[0, 1],
            dst_controller_address="10.0.0.2:47700",
            tp_group=None,
            synchronous=False,
        )
        pending_ok.task = worker._stage_stage3_submit_task(pending_ok, False)
        assert pending_ok.task is not None
        worker._apply_stage3_submit_outcome(
            tc._Stage3SubmitOutcome(
                task=pending_ok.task,
                error=None,
                submit_ms=0.1,
                attempted_at=base_t + 1.0,
            )
        )
        assert pending_ok.task is None

        # Already-released request path also breaks pending.task.
        worker._stage3_submitted_loads.pop("dst_bo", None)
        pending_rel = worker._build_stage3_pending_submit(
            destination_req_id="dst_bo",
            req_meta=req_meta,
            dst_transfer_blocks=[0, 1],
            dst_controller_address="10.0.0.2:47700",
            tp_group=None,
            synchronous=False,
        )
        pending_rel.task = worker._stage_stage3_submit_task(pending_rel, False)
        assert pending_rel.task is not None
        worker._apply_stage3_submit_outcome(
            tc._Stage3SubmitOutcome(
                task=pending_rel.task,
                error=None,
                submit_ms=0.1,
                attempted_at=base_t + 2.0,
            )
        )
        assert pending_rel.task is None

        # Non-retryable error path also breaks pending.task.
        worker._stage3_submitted_loads["dst_bo"] = 77
        pending_err = worker._build_stage3_pending_submit(
            destination_req_id="dst_bo",
            req_meta=req_meta,
            dst_transfer_blocks=[0, 1],
            dst_controller_address="10.0.0.2:47700",
            tp_group=None,
            synchronous=False,
        )
        pending_err.task = worker._stage_stage3_submit_task(pending_err, False)
        assert pending_err.task is not None
        worker._apply_stage3_submit_outcome(
            tc._Stage3SubmitOutcome(
                task=pending_err.task,
                error=RuntimeError("fatal transport error"),
                submit_ms=0.1,
                attempted_at=base_t + 3.0,
            )
        )
        assert pending_err.task is None

    def test_work_units_cache_hit_and_invalidation(self, monkeypatch):
        """Source and destination RaidenId work-unit caches reuse immutable
        lists on repeated calls, return defensive copies, and invalidate on
        function or module replacement."""
        import sys

        helper = TestStage3SlicedConsumerLifecycle()
        worker, *_ = helper._make_consumer(
            monkeypatch,
            packed_rows=4,
            slice_pages=0,
            tp_rank=0,
            tp_size=4,
            tp_group=None,
        )
        # Restore real bound methods bypassed by _make_consumer().
        monkeypatch.setattr(
            worker,
            "_stage3_source_work_units",
            TPURaidenConnectorWorker._stage3_source_work_units.__get__(
                worker, TPURaidenConnectorWorker
            ),
        )
        monkeypatch.setattr(
            worker,
            "_raiden_hbm_memory_type",
            TPURaidenConnectorWorker._raiden_hbm_memory_type,
        )
        calls_v1: list[dict[str, Any]] = []

        def _build_v1(fields: dict[str, Any]) -> tuple[str, str]:
            calls_v1.append(dict(fields))
            return ("v1", str(fields["job_replica_id"]))

        monkeypatch.setattr(worker, "_new_raiden_id", _build_v1)
        req_meta = helper._load_meta("src_c", 90, [0, 1], slice_pages=0)
        req_meta.src_parallelism = 4
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "4")

        s1 = worker._stage3_source_work_units(req_meta)
        s1.append(("mutated", "x"))
        s2 = worker._stage3_source_work_units(req_meta)
        assert len(calls_v1) == 4
        assert len(s2) == 4
        assert s2[0][0] == "v1"

        d1 = worker._raiden_destination_work_units()
        d1.clear()
        d2 = worker._raiden_destination_work_units()
        assert len(calls_v1) == 8
        assert len(d2) == 4
        assert d2[0][0] == "v1"

        # Replacing _new_raiden_id invalidates both caches immediately.
        calls_v2: list[dict[str, Any]] = []

        def _build_v2(fields: dict[str, Any]) -> tuple[str, str]:
            calls_v2.append(dict(fields))
            return ("v2", str(fields["job_replica_id"]))

        monkeypatch.setattr(worker, "_new_raiden_id", _build_v2)
        assert worker._stage3_source_work_units(req_meta)[0][0] == "v2"
        assert worker._raiden_destination_work_units()[0][0] == "v2"
        assert len(calls_v2) == 8

        # Replacing sys.modules["tpu_sync.rpc.raiden_controller"] invalidates.
        fake_rpc_1 = SimpleNamespace(
            RaidenId=lambda **kw: ("rpc1", kw["job_replica_id"]),
            RaidenMemoryType=SimpleNamespace(HBM="hbm1"),
        )
        fake_rpc_2 = SimpleNamespace(
            RaidenId=lambda **kw: ("rpc2", kw["job_replica_id"]),
            RaidenMemoryType=SimpleNamespace(HBM="hbm2"),
        )
        monkeypatch.setattr(
            worker,
            "_new_raiden_id",
            TPURaidenConnectorWorker._new_raiden_id,
        )
        monkeypatch.setitem(sys.modules, "tpu_sync.rpc.raiden_controller", fake_rpc_1)
        assert worker._stage3_source_work_units(req_meta)[0][0] == "rpc1"
        assert worker._raiden_destination_work_units()[0][0] == "rpc1"
        assert worker._raiden_hbm_memory_type() == "hbm1"
        monkeypatch.setitem(sys.modules, "tpu_sync.rpc.raiden_controller", fake_rpc_2)
        assert worker._stage3_source_work_units(req_meta)[0][0] == "rpc2"
        assert worker._raiden_destination_work_units()[0][0] == "rpc2"
        assert worker._raiden_hbm_memory_type() == "hbm2"

        # In-place attribute monkeypatch on RaidenId also invalidates caches.
        monkeypatch.setattr(
            fake_rpc_2,
            "RaidenId",
            lambda **kw: ("rpc2_inplace", kw["job_replica_id"]),
        )
        assert worker._stage3_source_work_units(req_meta)[0][0] == "rpc2_inplace"
        assert worker._raiden_destination_work_units()[0][0] == "rpc2_inplace"

    def test_producer_two_lane_bypass_draft_parity_cancel_and_multirank_skew(
        self, monkeypatch
    ):
        """Producer 2-lane static partition eliminates HoL blocking behind
        giant sends, preserves draft SWA row-lane parity on all exit paths,
        supports cancel/dedup, and stays deadlock-free under TP release skew."""
        pack_batches: list[list[int]] = []

        def _fake_pack(
            staging: Any,
            src_blocks: Any,
            dst_rows: Any,
            chunk_max: int = 128,
        ) -> None:
            del staging, src_blocks, chunk_max
            pack_batches.append(list(dst_rows))

        monkeypatch.setattr(ps, "pack_blocks_chunked", _fake_pack)

        def _make_ctrl() -> PackedStage3StagingController:
            ctrl = PackedStage3StagingController(
                tag=TAG_MM3_PACKED,
                staging=MagicMock(pools=["p0"]),
                rows=StagingRows(10),
                draft_tag=TAG_MM3_DRAFT_PACKED,
                draft_staging=MagicMock(pools=["d0"]),
                draft_rows=StagingRows(10),
                draft_sliding_window=2048,
                small_lane_rows=4,
                small_lane_max_pages=2,
            )
            ctrl.sync_staging = lambda: None  # type: ignore[method-assign]
            return ctrl

        ctrl = _make_ctrl()
        assert ctrl.max_transfer_rows == 6
        assert ctrl._small_rows is not None
        assert ctrl._small_draft_rows is not None

        # Requests exceeding large-lane capacity (6) fail fast.
        with pytest.raises(ValueError, match="exceeding capacity 6"):
            ctrl.enqueue_sends(
                reqs_to_send={
                    "too_big": SendMeta(
                        uuid=1,
                        local_block_ids=list(range(7)),
                        num_tokens=7 * 1024,
                        expiration_time=9e9,
                    )
                },
                terminal_sends={},
                registered_sends={},
                page_tokens=128,
                src_dcp_size=8,
            )

        # Enqueue G1 (5 pages, fits large), G2 (4 pages, blocks large),
        # S1 (2 pages, fits small), S2 (2 pages, fits small), S3 (1 page, waits
        # in small).
        ctrl.enqueue_sends(
            reqs_to_send={
                "G1": SendMeta(
                    uuid=10,
                    local_block_ids=[0, 1, 2, 3, 4],
                    num_tokens=5 * 1024,
                    expiration_time=9e9,
                ),
                "G2": SendMeta(
                    uuid=11,
                    local_block_ids=[10, 11, 12, 13],
                    num_tokens=4 * 1024,
                    expiration_time=9e9,
                ),
                "S1": SendMeta(
                    uuid=12,
                    local_block_ids=[20, 21],
                    num_tokens=2 * 1024,
                    expiration_time=9e9,
                ),
                "S2": SendMeta(
                    uuid=13,
                    local_block_ids=[30, 31],
                    num_tokens=2 * 1024,
                    expiration_time=9e9,
                ),
                "S3": SendMeta(
                    uuid=14,
                    local_block_ids=[40],
                    num_tokens=1024,
                    expiration_time=9e9,
                ),
            },
            terminal_sends={},
            registered_sends={},
            page_tokens=128,
            src_dcp_size=8,
        )
        assert ctrl.num_pending_sends == 5

        registered: list[str] = []

        def _reg(req_id, req_meta, scheduler_ids, src_rows, pool_spans):
            del req_meta, scheduler_ids, src_rows, pool_spans
            registered.append(req_id)
            return True

        def _drain(target: PackedStage3StagingController, reg_fn: Any) -> None:
            target.drain_pending_sends(
                page_tokens=128,
                src_dcp_size=8,
                transfer_rank=0,
                transfer_parallelism=2,
                row_bytes=1024,
                draft_row_bytes=256,
                register_one=reg_fn,
            )

        _drain(ctrl, _reg)
        # S1 and S2 bypassed blocked G2; G1 + S1 + S2 packed in ONE target call!
        assert set(registered) == {"S1", "S2", "G1"}
        # One target pack call + one draft pack call for the combined wave.
        assert len(pack_batches) == 2
        assert ctrl.num_pending_sends == 2
        assert {rid for rid, _ in ctrl.iter_pending_sends()} == {"S3", "G2"}

        # Verify disjoint row ownership & draft lane parity.
        assert set(ctrl.send_rows["S1"]) <= ctrl._small_row_ids
        assert set(ctrl.send_rows["S2"]) <= ctrl._small_row_ids
        assert set(ctrl.send_rows["G1"]).isdisjoint(ctrl._small_row_ids)
        assert set(ctrl.draft_send_rows["S1"]) <= ctrl._small_draft_row_ids
        assert set(ctrl.draft_send_rows["G1"]).isdisjoint(ctrl._small_draft_row_ids)

        # Dedup detects S3 in small pending queue; cancel drops S3 cleanly.
        ctrl.enqueue_sends(
            reqs_to_send={
                "S3": SendMeta(
                    uuid=14,
                    local_block_ids=[40],
                    num_tokens=1024,
                    expiration_time=9e9,
                )
            },
            terminal_sends={},
            registered_sends={},
            page_tokens=128,
            src_dcp_size=8,
        )
        assert ctrl.num_pending_sends == 2
        dropped = ctrl.cancel_pending_send_slices(["S3"])
        assert [d.slice_req_id for d in dropped] == ["S3"]
        assert ctrl.num_pending_sends == 1

        # Releasing G1 unblocks G2 immediately even while small lane is full!
        ctrl.release_send_rows("G1")
        _drain(ctrl, _reg)
        assert "G2" in ctrl.send_rows
        assert not ctrl.has_pending_sends

        # Releasing remaining rows restores 100% of both target & draft pools.
        for rid in ("S1", "S2", "G2"):
            ctrl.release_send_rows(rid)
        assert ctrl.rows.num_free == 6
        assert ctrl._small_rows.num_free == 4
        assert ctrl.draft_rows is not None and ctrl.draft_rows.num_free == 6
        assert ctrl._small_draft_rows.num_free == 4

        # Exception rollback during pack returns both lanes cleanly.
        ctrl.enqueue_sends(
            reqs_to_send={
                "RB_S": SendMeta(
                    uuid=20,
                    local_block_ids=[1, 2],
                    num_tokens=2048,
                    expiration_time=9e9,
                ),
                "RB_L": SendMeta(
                    uuid=21,
                    local_block_ids=[3, 4, 5],
                    num_tokens=3072,
                    expiration_time=9e9,
                ),
            },
            terminal_sends={},
            registered_sends={},
            page_tokens=128,
            src_dcp_size=8,
        )

        def _boom(*args: Any, **kwargs: Any) -> None:
            raise RuntimeError("pack failed")

        monkeypatch.setattr(ps, "pack_blocks_chunked", _boom)
        with pytest.raises(RuntimeError, match="pack failed"):
            _drain(ctrl, _reg)
        assert ctrl.rows.num_free == 6
        assert ctrl._small_rows.num_free == 4
        assert ctrl.draft_rows.num_free == 6
        assert ctrl._small_draft_rows.num_free == 4

        # 2-rank staggered-release multi-rank skew: zero AB-BA deadlock.
        monkeypatch.setattr(ps, "pack_blocks_chunked", _fake_pack)
        rank0 = _make_ctrl()
        rank1 = _make_ctrl()
        stream = {
            "G1": SendMeta(
                uuid=101,
                local_block_ids=[0, 1, 2, 3],
                num_tokens=4096,
                expiration_time=9e9,
            ),
            "G2": SendMeta(
                uuid=102,
                local_block_ids=[4, 5, 6, 7],
                num_tokens=4096,
                expiration_time=9e9,
            ),
            "S1": SendMeta(
                uuid=103,
                local_block_ids=[8, 9],
                num_tokens=2048,
                expiration_time=9e9,
            ),
            "S2": SendMeta(
                uuid=104,
                local_block_ids=[10, 11],
                num_tokens=2048,
                expiration_time=9e9,
            ),
            "S3": SendMeta(
                uuid=105,
                local_block_ids=[12, 13],
                num_tokens=2048,
                expiration_time=9e9,
            ),
            "G3": SendMeta(
                uuid=106,
                local_block_ids=[14, 15, 16, 17],
                num_tokens=4096,
                expiration_time=9e9,
            ),
        }
        for rank_ctrl in (rank0, rank1):
            rank_ctrl.enqueue_sends(
                reqs_to_send=stream,
                terminal_sends={},
                registered_sends={},
                page_tokens=128,
                src_dcp_size=8,
            )
            _drain(rank_ctrl, lambda *a: True)

        # Complete sends only when registered on BOTH ranks, with opposite
        # staggered release order across rank 0 and rank 1.
        completed: set[str] = set()
        for _ in range(10):
            both_reg = (set(rank0.send_rows) & set(rank1.send_rows)) - completed
            if not both_reg:
                break
            ordered = sorted(both_reg)
            # Staggered release: rank0 drops first item, rank1 drops last item.
            r0_drop = ordered[0]
            r1_drop = ordered[-1]
            rank0.release_send_rows(r0_drop)
            rank1.release_send_rows(r1_drop)
            # Drain while skewed, then release counterparts.
            _drain(rank0, lambda *a: True)
            _drain(rank1, lambda *a: True)
            if r1_drop != r0_drop:
                rank0.release_send_rows(r1_drop)
                rank1.release_send_rows(r0_drop)
                _drain(rank0, lambda *a: True)
                _drain(rank1, lambda *a: True)
            completed.add(r0_drop)
            completed.add(r1_drop)

        assert completed == set(stream)
        for rank_ctrl in (rank0, rank1):
            assert not rank_ctrl.has_pending_sends
            assert rank_ctrl.rows.num_free == 6
            assert rank_ctrl._small_rows is not None
            assert rank_ctrl._small_rows.num_free == 4
            assert rank_ctrl.draft_rows is not None
            assert rank_ctrl.draft_rows.num_free == 6
            assert rank_ctrl._small_draft_rows is not None
            assert rank_ctrl._small_draft_rows.num_free == 4

    def test_producer_small_lane_controller_bounds_and_unified_admission(
        self, monkeypatch
    ):
        """Optional 2-lane controller bounds remain enforced, while producer
        Stage-3 admission keeps all packed_staging_rows in one unified FIFO
        lane (no 512-row small-lane partition starving <=256-page sends)."""
        # Controller rejects unreachable large lane (small_lane_max_pages >= large).
        with pytest.raises(ValueError, match="small_lane_max_pages"):
            PackedStage3StagingController(
                tag=TAG_MM3_PACKED,
                staging=MagicMock(pools=["p0"]),
                rows=StagingRows(10),
                small_lane_rows=6,
                small_lane_max_pages=4,
            )

        # Consumer methods fail fast when 2-lane producer partitioning is active.
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(10),
            small_lane_rows=4,
            small_lane_max_pages=2,
        )
        with pytest.raises(ValueError, match="producer sends"):
            ctrl.enqueue_load(
                req_id="c1",
                req_meta=SimpleNamespace(num_tokens=1024, has_draft=False),
                local_blocks=[0],
                synchronous=False,
            )
        with pytest.raises(ValueError, match="producer sends"):
            ctrl.drain_pending_loads(
                tp_group=None,
                tp_rank=0,
                aborted_req_ids=set(),
                load_block_ids={},
                reclaim_delay_s=1.0,
                on_drop=lambda *a: None,
                on_dispatch=lambda *a: None,
            )

        # Real producer admission with surplus packed_staging_rows (1536 vs
        # max_req_blocks=16) must leave all 1536 target+draft rows unified.
        import torch
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            KVCacheConfig,
            KVCacheGroupSpec,
            MLAAttentionSpec,
            UniformTypeKVCacheSpecs,
        )

        from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
            TAG_MM3_DRAFT,
            build_minimax_m3_pool_manifest,
        )
        from vllm_torchtpu.offload.raiden_staging import STAGING_LANES

        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_WIRE_DMA", "0")
        cfg = minimax_m3_vllm_config(
            is_producer=True, block_size=128, dcp_size=8, packed_staging_rows=1536
        )
        cfg.kv_transfer_config.kv_connector_extra_config["draft_kv_swa_cap"] = True
        caches = minimax_m3_named_kv_caches(
            num_blocks=16, num_layers=1, num_draft_layers=2
        )
        raw_manifest = build_minimax_m3_pool_manifest(
            named_kv_caches=caches, raw_tensors=(), block_size_tokens=128
        )
        target_raw_bytes = sum(
            raw_manifest.storages[p.storage_index][0].numel()
            * raw_manifest.storages[p.storage_index].element_size()
            for p in raw_manifest.pools
            if p.tag != TAG_MM3_DRAFT
        )
        draft_raw_bytes = sum(
            raw_manifest.storages[p.storage_index][0].numel()
            * raw_manifest.storages[p.storage_index].element_size()
            for p in raw_manifest.pools
            if p.tag == TAG_MM3_DRAFT
        )
        leaves_map = {
            "model.layers.0.self_attn": MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=target_raw_bytes // 128,
                dtype=torch.uint8,
            ),
            "draft.layers.0.self_attn": FullAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=draft_raw_bytes // (2 * 128),
                dtype=torch.uint8,
                sliding_window=4096,
            ),
        }
        kv_cfg = KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    list(leaves_map),
                    UniformTypeKVCacheSpecs(block_size=128, kv_cache_specs=leaves_map),
                )
            ],
        )
        worker = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
        worker.vllm_config = cfg
        worker.is_producer = True
        worker.dp_rank = 0
        worker._stage3_all_gather = tc.ShmObjectAllGather()
        worker._raiden_transfer_engine = None
        worker.named_kv_caches = caches

        class _FakeStaging:
            def __init__(
                self, pools, *, num_blocks, rows, device, dma=False, wide=None
            ):
                self.row_bytes = 4096
                self.tensor = torch.zeros(
                    (rows, self.row_bytes // STAGING_LANES, STAGING_LANES),
                    dtype=torch.int8,
                )

            def precompile(self, *, max_pairs=None):
                return None

        monkeypatch.setattr(
            "vllm_torchtpu.offload.raiden_staging.StagingBuffer", _FakeStaging
        )
        monkeypatch.setattr(
            "vllm_torchtpu.utils.synchronize_tensors", lambda _t, wait=True: None
        )
        monkeypatch.setattr(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest."
            "materialize_storages",
            lambda _m: None,
        )
        monkeypatch.setattr(
            tc, "_resolved_reshard_controller_address", lambda _dp: "127.0.0.1:9999"
        )
        worker._maybe_host_reshard_store = lambda: None
        worker._max_request_blocks = lambda: 16
        worker._raiden_minimax_admission_topology = lambda: "1P1D_TP8_DCP8"
        worker._construct_raiden_transfer_engine = lambda _s, num_slots=1: MagicMock()
        worker._register_raiden_pools = lambda *_a, **_kw: {}
        worker._register_raiden_stage3_work_unit = lambda **_kw: {}

        fake_runner = SimpleNamespace(kv_cache_config=kv_cfg, kv_cache_raw_tensors=())
        worker._admit_raiden_minimax_kv_cache(fake_runner)
        admitted = worker._stage3_packed
        assert admitted is not None
        assert admitted.rows.num_free == 1536
        assert admitted.max_transfer_rows == 1536
        assert admitted._small_rows is None
        assert admitted.draft_rows is not None
        assert admitted.draft_rows.num_free == 1536
        assert admitted._small_draft_rows is None

    def test_producer_two_lane_async_pack_cancel_and_pre_register_rollback(
        self, monkeypatch
    ):
        """Async 2-lane packing returns small-lane target+draft rows cleanly on
        cancel, register_one False/exception, and return_unregistered_send_rows."""
        monkeypatch.setattr(ps, "pack_blocks_chunked", lambda *a, **kw: None)
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(10),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d0"]),
            draft_rows=StagingRows(10),
            draft_sliding_window=2048,
            small_lane_rows=4,
            small_lane_max_pages=2,
        )
        ev = _FakePackEvent(retired=False)
        ctrl.enqueue_staging_pack_fence = lambda: ev  # type: ignore[method-assign]
        monkeypatch.setattr(ps, "event_is_retired", lambda e: e.retired)

        ctrl.enqueue_sends(
            reqs_to_send={
                "S_cancel": SendMeta(
                    uuid=201,
                    local_block_ids=[0, 1],
                    num_tokens=2048,
                    expiration_time=9e9,
                ),
                "S_false": SendMeta(
                    uuid=202,
                    local_block_ids=[2],
                    num_tokens=1024,
                    expiration_time=9e9,
                ),
                "S_ok": SendMeta(
                    uuid=203,
                    local_block_ids=[3],
                    num_tokens=1024,
                    expiration_time=9e9,
                ),
            },
            terminal_sends={},
            registered_sends={},
            page_tokens=128,
            src_dcp_size=8,
        )
        ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=8,
            transfer_rank=0,
            transfer_parallelism=1,
            row_bytes=1024,
            draft_row_bytes=256,
            register_one=lambda *a: True,
            asynchronous=True,
        )
        assert ctrl._small_rows is not None and ctrl._small_rows.num_free == 0
        ctrl.cancel_packing_send_slices(["S_cancel"])
        ev.retired = True

        seen_spans: dict[str, tuple[list[int], list[Any]]] = {}

        def _reg_mixed(req_id, req_meta, scheduler_ids, src_rows, pool_spans):
            del req_meta, scheduler_ids
            if req_id == "S_false":
                return False
            seen_spans[req_id] = (list(src_rows), list(pool_spans))
            return True

        ctrl.drain_packing_sends(register_one=_reg_mixed)
        # S_cancel (2 rows) and S_false (1 row) returned to small lane; S_ok (1) live.
        assert ctrl._small_rows.num_free == 3
        assert ctrl._small_draft_rows is not None
        assert ctrl._small_draft_rows.num_free == 3
        assert list(ctrl.send_rows) == ["S_ok"]

        # Simulate pre-register failure rollback via return_unregistered_send_rows.
        s_ok_rows = ctrl.send_rows.pop("S_ok")
        ctrl.draft_send_rows.pop("S_ok", None)
        ctrl.return_unregistered_send_rows(s_ok_rows, seen_spans["S_ok"][1])
        assert ctrl._small_rows.num_free == 4
        assert ctrl._small_draft_rows.num_free == 4
        assert ctrl.rows.num_free == 6
        assert ctrl.draft_rows is not None and ctrl.draft_rows.num_free == 6


class TestStage3Wave5CDecodeWindowAndSrpt:
    """Unit tests for Wave 5C Decode Stage-3 SRPT + wire cap and
    ``dst_window_blocks`` sub-transfer windowing with disjoint draft rows
    and consumer/producer failure quarantine."""

    @staticmethod
    def _load_meta(
        *, num_tokens: int, skip_tokens: int = 0, has_draft: bool = True
    ) -> SimpleNamespace:
        return SimpleNamespace(
            num_tokens=num_tokens,
            skip_tokens=skip_tokens,
            has_draft=has_draft,
        )

    def test_staging_rows_reverse_and_take_disjoint_pair(self):
        fwd = StagingRows(6)
        rev = StagingRows(6)
        # PackedStage3StagingController reverses draft_rows when dst_window_blocks > 0.
        ctrl_rev = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=fwd,
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d0"]),
            draft_rows=rev,
            draft_sliding_window=1024,
            dst_window_blocks=4,
        )
        assert ctrl_rev.draft_rows is rev
        assert fwd.take(3) == [0, 1, 2]
        assert rev.take(3) == [5, 4, 3]
        fwd.give([0, 1, 2])
        rev.give([5, 4, 3])
        assert fwd.num_free == 6 and rev.num_free == 6

        # Normal disjoint allocation across full opposite-end pools.
        res = take_disjoint_pair(fwd, 4, rev, 2)
        assert res is not None
        t_rows, d_rows, is_disjoint = res
        assert is_disjoint is True
        assert len(t_rows) == 4 and len(d_rows) == 2
        assert set(t_rows).isdisjoint(d_rows)
        assert fwd.num_free == 2 and rev.num_free == 4
        fwd.give(t_rows)
        rev.give(d_rows)
        assert fwd.num_free == 6 and rev.num_free == 6

        # Tight exact boundary: T={0,1,2} (|T|=3), D={1,2,3} (|D|=3),
        # |T | D| = 4 == t(2) + d(2). Must pick T\D={0} first plus one shared
        # element so D still retains two disjoint rows.
        t_tight = StagingRows(4)
        d_tight = StagingRows(4)
        assert t_tight.take(4) == [0, 1, 2, 3]
        t_tight.give([0, 1, 2])
        assert d_tight.take(4) == [0, 1, 2, 3]
        d_tight.give([1, 2, 3])
        # Stack order of t_tight._free puts shared {1, 2} on top of T\D {0},
        # so naive LIFO would grab {2, 1} and break disjointness.
        tight_res = take_disjoint_pair(t_tight, 2, d_tight, 2)
        assert tight_res is not None
        t_got, d_got, tight_disjoint = tight_res
        assert tight_disjoint is True
        assert 0 in t_got
        assert set(t_got).isdisjoint(d_got)
        assert len(t_got) == 2 and len(d_got) == 2
        assert t_tight.num_free == 1 and d_tight.num_free == 1

        # Impossible disjointness: T={0,1}, D={0,1}, t=2, d=1 -> |T|D|=2 < 3.
        # Must fall back without returning None (zero deadlock) and set False.
        t_fb = StagingRows(2)
        d_fb = StagingRows(2)
        fb_res = take_disjoint_pair(t_fb, 2, d_fb, 1)
        assert fb_res is not None
        t_ov, d_ov, fb_disjoint = fb_res
        assert fb_disjoint is False
        assert len(t_ov) == 2 and len(d_ov) == 1
        assert t_fb.num_free == 0 and d_fb.num_free == 1

        # Insufficient rows returns None without mutating either pool.
        t_low = StagingRows(3)
        d_low = StagingRows(3)
        assert t_low.take(2) == [0, 1]
        assert take_disjoint_pair(t_low, 2, d_low, 1) is None
        assert t_low.num_free == 1 and d_low.num_free == 3

    def test_srpt_shortest_first_wire_cap_and_landed_exclusion(self):
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(200),
            load_srpt_credit_pages=192,
            load_wire_cap_pages=48,
            load_srpt_max_wait_s=5.0,
        )
        load_blocks = {
            "L64": list(range(64)),
            "S16": list(range(16)),
            "S32": list(range(32)),
            "S24": list(range(24)),
        }
        for rid in ("L64", "S16", "S32", "S24"):
            assert ctrl.enqueue_load(
                req_id=rid,
                req_meta=self._load_meta(num_tokens=len(load_blocks[rid]) * 512),
                local_blocks=load_blocks[rid],
                synchronous=False,
            )

        dispatched_order: list[str] = []
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=load_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: dispatched_order.append(rid),
        )
        # S16 (wire=16 < 48) and S24 (wire=40 < 48) and S32 (wire=72 >= 48)
        # bypass L64 in exact shortest-first order, then stop at wire cap.
        assert dispatched_order == ["S16", "S24", "S32"]
        assert ctrl._load_bypass_pages["L64"] == 16 + 24 + 32
        # Dispatched requests have SRPT tracking cleaned up (no memory leak).
        for done_id in ("S16", "S24", "S32"):
            assert done_id not in ctrl._load_enqueued_at
            assert done_id not in ctrl._load_bypass_pages

        # While wire_inflight >= 48, L64 waits.
        dispatched_order.clear()
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=load_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: dispatched_order.append(rid),
        )
        assert dispatched_order == []

        # Mark S16 unpacked and S24/S32 rank-0 retired in rank_retirements
        # (simulating rank-0 done while rank-1 has not yet synced retirement).
        # Even though recv_rows still holds all 3, wire_inflight is 0 so the
        # oversized L64 (64 > cap 48) launches immediately without starving NIC.
        ctrl.unpacked_reqs.add("S16")
        ctrl.rank_retirements["S24"] = {0: True}
        ctrl.rank_retirements["S32"] = {0: True}

        class _TwoRankHoldGroup:
            world_size = 2

            def broadcast_object(self, obj, src=0):
                return obj

        ctrl._all_gather = lambda _g, obj: [obj, {}]  # type: ignore[assignment]
        ctrl.drain_pending_loads(
            tp_group=_TwoRankHoldGroup(),
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=load_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: dispatched_order.append(rid),
        )
        assert dispatched_order == ["L64"]
        assert "L64" not in ctrl._load_enqueued_at
        assert "L64" not in ctrl._load_bypass_pages

    def test_srpt_and_windowed_reqs_tp_lockstep_rank1_follows_rank0(self):
        """Rank 1 follows rank 0's broadcast SRPT + disjoint allocation and
        marks the exact same ``windowed_reqs`` without local row allocation."""
        r0 = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(20),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d0"]),
            draft_rows=StagingRows(20),
            draft_sliding_window=1024,
            dst_window_blocks=4,
            load_srpt_credit_pages=100,
            load_wire_cap_pages=100,
        )
        r1 = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p1"]),
            rows=StagingRows(20),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d1"]),
            draft_rows=StagingRows(20),
            draft_sliding_window=1024,
            dst_window_blocks=4,
            load_srpt_credit_pages=100,
            load_wire_cap_pages=100,
        )
        blocks = {"BIG": list(range(6)), "SMALL": list(range(3))}
        for ctrl in (r0, r1):
            ctrl._all_gather = lambda _g, obj: [obj, obj]  # type: ignore[assignment]
            for rid in ("BIG", "SMALL"):
                ctrl.enqueue_load(
                    req_id=rid,
                    req_meta=self._load_meta(
                        num_tokens=len(blocks[rid]) * 512, has_draft=True
                    ),
                    local_blocks=blocks[rid],
                    synchronous=False,
                    logical_block_tokens=512,
                )

        broadcast_box: list[Any] = []

        class _Rank0Group:
            world_size = 2

            def broadcast_object(self, obj, src=0):
                broadcast_box.append(obj)
                return obj

        class _Rank1Group:
            world_size = 2

            def broadcast_object(self, obj, src=0):
                del obj
                return broadcast_box[-1]

        r0_order: list[str] = []
        r1_order: list[str] = []
        r0.drain_pending_loads(
            tp_group=_Rank0Group(),
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=blocks,
            reclaim_delay_s=30.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: r0_order.append(rid),
            logical_block_tokens=512,
        )
        r1.drain_pending_loads(
            tp_group=_Rank1Group(),
            tp_rank=1,
            aborted_req_ids=set(),
            load_block_ids=blocks,
            reclaim_delay_s=30.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: r1_order.append(rid),
            logical_block_tokens=512,
        )
        assert r0_order == ["SMALL", "BIG"]
        assert r1_order == ["SMALL", "BIG"]
        assert r0.recv_rows == r1.recv_rows
        assert r0.draft_recv_rows == r1.draft_recv_rows
        assert r0.windowed_reqs == {"BIG"}
        assert r1.windowed_reqs == {"BIG"}
        assert set(r1.recv_rows["BIG"]).isdisjoint(r1.draft_recv_rows["BIG"])

    def test_srpt_credit_and_age_urgent_break_and_retried_exclusion(self, monkeypatch):
        now_box = [1000.0]
        monkeypatch.setattr(ps.time, "time", lambda: now_box[0])

        # 1) Cumulative bypass credit promotes oldest fresh load and reserves
        # staging capacity via `break` so smaller requests stop starving it.
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(70),
            load_srpt_credit_pages=40,
            load_wire_cap_pages=0,
            load_srpt_max_wait_s=10.0,
        )
        load_blocks = {
            "BIG": list(range(50)),
            "S1": list(range(20)),
            "S2": list(range(20)),
            "S3": list(range(10)),
        }
        for rid in ("BIG", "S1", "S2", "S3"):
            ctrl.enqueue_load(
                req_id=rid,
                req_meta=self._load_meta(num_tokens=len(load_blocks[rid]) * 512),
                local_blocks=load_blocks[rid],
                synchronous=False,
            )
        # Hold 15 rows so 55 free; S3(10) -> bypass=10, free=45; S1(20) ->
        # bypass=30, free=25; S2(20) -> bypass=50 >= 40, free=5.
        held = ctrl.rows.take(15)
        assert held is not None
        order: list[str] = []
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=load_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: order.append(rid),
        )
        assert order == ["S3", "S1", "S2"]
        assert ctrl._load_bypass_pages["BIG"] == 50

        # Enqueue another tiny S4(10) and free only 20 rows (25 free < BIG=50).
        # Because BIG is urgent (bypass 50 >= 40), S4 MUST NOT bypass BIG!
        load_blocks["S4"] = list(range(10))
        ctrl.enqueue_load(
            req_id="S4",
            req_meta=self._load_meta(num_tokens=5120),
            local_blocks=load_blocks["S4"],
            synchronous=False,
        )
        ctrl.rows.give(held)  # 20 free total (< 50, >= 10)
        order.clear()
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=load_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: order.append(rid),
        )
        assert order == []

        # 2) Age promotion (>= load_srpt_max_wait_s) promotes oldest fresh load
        # even with zero bypass credit.
        ctrl_age = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(100),
            load_srpt_credit_pages=999,
            load_wire_cap_pages=40,
            load_srpt_max_wait_s=0.5,
        )
        age_blocks = {"OLD": list(range(50)), "TINY": list(range(10))}
        ctrl_age.enqueue_load(
            req_id="OLD",
            req_meta=self._load_meta(num_tokens=50 * 512),
            local_blocks=age_blocks["OLD"],
            synchronous=False,
        )
        now_box[0] += 0.6
        ctrl_age.enqueue_load(
            req_id="TINY",
            req_meta=self._load_meta(num_tokens=10 * 512),
            local_blocks=age_blocks["TINY"],
            synchronous=False,
        )
        age_order: list[str] = []
        ctrl_age.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=age_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: age_order.append(rid),
        )
        assert age_order == ["OLD"]

        # 3) Draft-row shortage on an urgent load MUST still `break` instead of
        # skipping past it to let a non-draft request steal target rows.
        ctrl_draft_urg = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(30),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d0"]),
            draft_rows=StagingRows(4),
            draft_sliding_window=1024,
            load_srpt_credit_pages=10,
            load_wire_cap_pages=0,
            load_srpt_max_wait_s=0.5,
        )
        du_blocks = {"URG_DRAFT": list(range(10)), "NO_DRAFT": list(range(5))}
        ctrl_draft_urg.enqueue_load(
            req_id="URG_DRAFT",
            req_meta=self._load_meta(num_tokens=10 * 512, has_draft=True),
            local_blocks=du_blocks["URG_DRAFT"],
            synchronous=False,
            logical_block_tokens=512,
        )
        now_box[0] += 1.0  # URG_DRAFT is now age-urgent
        ctrl_draft_urg.enqueue_load(
            req_id="NO_DRAFT",
            req_meta=self._load_meta(num_tokens=5 * 512, has_draft=False),
            local_blocks=du_blocks["NO_DRAFT"],
            synchronous=False,
            logical_block_tokens=512,
        )
        # Hold 3/4 draft rows so only 1 draft row free (< draft_need=2), while
        # all 30 target rows are free (>= 10).
        assert ctrl_draft_urg.draft_rows is not None
        assert ctrl_draft_urg.draft_rows.take(3) is not None
        du_order: list[str] = []
        ctrl_draft_urg.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=du_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: du_order.append(rid),
            logical_block_tokens=512,
        )
        assert du_order == []

        # 4) Retried loads (`_retried_loads`) are excluded from oldest_fresh
        # and bypass-credit accrual so a deferred retry waiting on producer
        # staging never `break`-blocks fresh loads behind it.
        ctrl_ret = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(80),
            load_srpt_credit_pages=40,
            load_wire_cap_pages=0,
            load_srpt_max_wait_s=0.5,
        )
        ret_blocks = {
            "RETRY_BIG": list(range(50)),
            "FRESH_1": list(range(20)),
            "FRESH_2": list(range(20)),
            "FRESH_3": list(range(10)),
        }
        ctrl_ret.enqueue_load(
            req_id="RETRY_BIG",
            req_meta=self._load_meta(num_tokens=50 * 512),
            local_blocks=ret_blocks["RETRY_BIG"],
            synchronous=False,
        )
        # Dispatch once, then requeue_unarmed_load -> enters _retried_loads.
        ctrl_ret.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=ret_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda *_a: None,
        )
        ctrl_ret.requeue_unarmed_load(
            req_id="RETRY_BIG",
            req_meta=self._load_meta(num_tokens=50 * 512),
            synchronous=False,
            release_rows=True,
        )
        # Occupy 35 rows (45 free < RETRY_BIG=50), then enqueue FRESH_1(20)
        # and FRESH_2(20) so cumulative bypass reaches 40 >= credit=40.
        assert ctrl_ret.rows.take(35) is not None
        for rid in ("FRESH_1", "FRESH_2"):
            ctrl_ret.enqueue_load(
                req_id=rid,
                req_meta=self._load_meta(num_tokens=len(ret_blocks[rid]) * 512),
                local_blocks=ret_blocks[rid],
                synchronous=False,
            )
        first_wave: list[str] = []
        ctrl_ret.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=ret_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: first_wave.append(rid),
        )
        assert first_wave == ["FRESH_1", "FRESH_2"]
        # Free 10 rows (15 free < RETRY_BIG=50, >= FRESH_3=10) and enqueue
        # FRESH_3: RETRY_BIG must NOT have accrued urgent credit or block it.
        ctrl_ret.rows.give([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        ctrl_ret.enqueue_load(
            req_id="FRESH_3",
            req_meta=self._load_meta(num_tokens=10 * 512),
            local_blocks=ret_blocks["FRESH_3"],
            synchronous=False,
        )
        ret_order: list[str] = []
        ctrl_ret.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=ret_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: ret_order.append(rid),
        )
        assert ret_order == ["FRESH_3"]

        # 5) Retried load that sits starved past max_wait_s (not being re-queued)
        # MUST be rescued by age urgency so large deferred loads cannot starve
        # to their 30s deadline.
        now_box[0] += 0.6
        ctrl_ret.rows.give(list(range(10, 60)))  # 55 free >= RETRY_BIG(50)
        ret_blocks["FRESH_4"] = list(range(10))
        ctrl_ret.enqueue_load(
            req_id="FRESH_4",
            req_meta=self._load_meta(num_tokens=10 * 512),
            local_blocks=ret_blocks["FRESH_4"],
            synchronous=False,
        )
        rescue_order: list[str] = []
        ctrl_ret.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=ret_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: rescue_order.append(rid),
        )
        assert rescue_order[0] == "RETRY_BIG"

        # 6) Stuck large load (> wire_cap) must NOT freeze all other loads for
        # 60s, while healthy transfers up to 4.0s stay counted in wire_inflight
        # (wire_stale_s = max(max_wait_s * 8.0, 4.0)).
        ctrl_stuck = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(400),
            load_srpt_credit_pages=128,
            load_wire_cap_pages=128,
            load_srpt_max_wait_s=0.5,
        )
        stuck_blocks = {"STUCK": list(range(200)), "NEXT": list(range(32))}
        ctrl_stuck.enqueue_load(
            req_id="STUCK",
            req_meta=self._load_meta(num_tokens=200 * 512),
            local_blocks=stuck_blocks["STUCK"],
            synchronous=False,
        )
        ctrl_stuck.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=stuck_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda *_a: None,
        )
        ctrl_stuck.enqueue_load(
            req_id="NEXT",
            req_meta=self._load_meta(num_tokens=32 * 512),
            local_blocks=stuck_blocks["NEXT"],
            synchronous=False,
        )
        # At t+0.5s and t+2.1s (< 4.0s stale threshold), STUCK still holds cap.
        for delta_s in (0.5, 1.6):
            now_box[0] += delta_s
            out_early: list[str] = []
            ctrl_stuck.drain_pending_loads(
                tp_group=None,
                tp_rank=0,
                aborted_req_ids=set(),
                load_block_ids=stuck_blocks,
                reclaim_delay_s=60.0,
                on_drop=lambda *_a: None,
                on_dispatch=lambda rid, *_a, buf=out_early: buf.append(rid),
            )
            assert out_early == []
        # Past t+4.1s (>= wire_stale_s), NEXT flows instead of freezing 60s.
        now_box[0] += 2.0
        out_escaped: list[str] = []
        ctrl_stuck.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=stuck_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: out_escaped.append(rid),
        )
        assert out_escaped == ["NEXT"]

    def test_consumer_windowed_failure_quarantine_and_non_disjoint_fallback(
        self, monkeypatch
    ):
        now_box = [2000.0]
        monkeypatch.setattr(ps.time, "time", lambda: now_box[0])

        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(12),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d0"]),
            draft_rows=StagingRows(12),
            draft_sliding_window=1024,
            dst_window_blocks=4,
        )
        blocks = {
            "R_WIN": list(range(6)),  # > 4 -> windowed + disjoint draft rows
            "R_SMALL": list(range(3)),  # <= 4 -> not windowed
        }
        ctrl.enqueue_load(
            req_id="R_WIN",
            req_meta=self._load_meta(num_tokens=6 * 512, has_draft=True),
            local_blocks=blocks["R_WIN"],
            synchronous=False,
            logical_block_tokens=512,
        )
        ctrl.enqueue_load(
            req_id="R_SMALL",
            req_meta=self._load_meta(num_tokens=3 * 512, has_draft=True),
            local_blocks=blocks["R_SMALL"],
            synchronous=False,
            logical_block_tokens=512,
        )
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=blocks,
            reclaim_delay_s=30.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda *_a: None,
            logical_block_tokens=512,
        )
        assert "R_WIN" in ctrl.windowed_reqs
        assert "R_SMALL" not in ctrl.windowed_reqs
        assert set(ctrl.recv_rows["R_WIN"]).isdisjoint(ctrl.draft_recv_rows["R_WIN"])

        # Native failure on both (neither is expired_uncertain):
        # R_SMALL releases rows immediately; R_WIN MUST quarantine target+draft!
        ctrl.handle_transfer_outcomes(
            done_recving=[],
            failed_recving=["R_WIN", "R_SMALL"],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
            load_block_ids=blocks,
        )
        assert ctrl.local_retired["R_SMALL"] is True
        assert ctrl.local_retired["R_WIN"] is False

        ctrl.sync_consumer_retirements(
            tp_group=None,
            tp_rank=0,
            reclaim_delay_s=30.0,
        )
        assert "R_WIN" not in ctrl.windowed_reqs
        assert "R_WIN" in ctrl.quarantined
        assert "R_WIN" in ctrl.draft_quarantined
        assert "R_SMALL" not in ctrl.quarantined
        # 6 target rows quarantined, 6 free; 2 draft rows quarantined, 10 free.
        assert ctrl.rows.num_free == 6
        assert ctrl.draft_rows is not None and ctrl.draft_rows.num_free == 10

        # After reclaim_delay_s elapses, quarantined rows return cleanly.
        now_box[0] += 31.0
        ctrl.sync_consumer_retirements(
            tp_group=None,
            tp_rank=0,
            reclaim_delay_s=30.0,
        )
        assert not ctrl.quarantined and not ctrl.draft_quarantined
        assert ctrl.rows.num_free == 12 and ctrl.draft_rows.num_free == 12

        # Non-disjoint fallback when pools are too tight: must dispatch without
        # deadlock and omit request from windowed_reqs.
        ctrl_tight = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(4),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d0"]),
            draft_rows=StagingRows(4),
            draft_sliding_window=1024,
            dst_window_blocks=2,
        )
        tight_blocks = {"R_TIGHT": list(range(3))}  # need=3 + draft=2 = 5 > 4
        ctrl_tight.enqueue_load(
            req_id="R_TIGHT",
            req_meta=self._load_meta(num_tokens=3 * 512, has_draft=True),
            local_blocks=tight_blocks["R_TIGHT"],
            synchronous=False,
            logical_block_tokens=512,
        )
        dispatched: list[str] = []
        ctrl_tight.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=tight_blocks,
            reclaim_delay_s=30.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: dispatched.append(rid),
            logical_block_tokens=512,
        )
        assert dispatched == ["R_TIGHT"]
        assert "R_TIGHT" not in ctrl_tight.windowed_reqs
        assert ctrl_tight._window_disjoint_fallbacks == 1

    def test_connector_dst_window_blocks_kwargs_and_capability_gate(self, monkeypatch):
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)

        worker = TPURaidenConnectorWorker(minimax_m3_vllm_config(is_producer=False))
        worker.tp_rank = 0
        worker.tp_size = 8
        worker._stage3_row_geometry = {
            TAG_MM3_PACKED: (32768, 32768),
            TAG_MM3_DRAFT_PACKED: (16384, 16384),
        }
        worker._stage3_state_group_count = 0
        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(16),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(pools=["d0"]),
            draft_rows=StagingRows(16),
            draft_sliding_window=1024,
            dst_window_blocks=4,
        )
        worker._stage3_packed = packed
        fake_facade = MagicMock()
        fake_facade.start_transfer.return_value = True
        worker._stage3_source_facades["10.0.0.1:47700"] = fake_facade
        monkeypatch.setattr(
            worker, "_stage3_source_work_units", lambda _meta: ["src0"] * 8
        )
        monkeypatch.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")

        # Windowed request with draft -> [4, 0] in BOTH submit paths.
        packed.recv_rows["dst-win"] = [0, 1, 2, 3, 4, 5]
        packed.draft_recv_rows["dst-win"] = [15, 14]
        packed.windowed_reqs.add("dst-win")
        req_meta = _Stage3LoadMeta(
            uuid=777,
            source_req_id="src-win",
            local_block_ids=[0, 1, 2, 3, 4, 5],
            num_tokens=6 * 512,
            src_controller_address="10.0.0.1:47700",
            src_job_name="prefill",
            src_engine_id="prefill-engine",
            src_data_replica_idx=0,
            src_parallelism=8,
            has_draft=True,
        )
        pending = _Stage3PendingSubmit(
            destination_req_id="dst-win",
            source_req_id="src-win",
            req_meta=req_meta,
            uuid=777,
            num_tokens=6 * 512,
            local_blocks=[0, 1, 2, 3, 4, 5],
            dst_controller_address="10.0.0.2:47700",
            dst_units=["dst0"] * 8,
            defer_deadline=None,
            first_attempt_s=0.0,
        )
        task = worker._stage_stage3_submit_task(pending, synchronous=True)
        assert task is not None
        assert task.call_kwargs["transfer_pool_tags"] == [
            TAG_MM3_PACKED,
            TAG_MM3_DRAFT_PACKED,
        ]
        assert task.call_kwargs["dst_window_blocks"] == [4, 0]

        captured: dict[str, Any] = {}
        monkeypatch.setattr(
            worker,
            "_start_stage3_transfer_with_d5_retry",
            lambda _f, **kw: captured.update(kw) or True,
        )
        status, _, err, _, _ = worker._submit_stage3_load_as_leader(
            req_meta=req_meta,
            source_req_id="src-win",
            destination_req_id="dst-win",
            uuid=777,
            num_tokens=6 * 512,
            local_blocks=[0, 1, 2, 3, 4, 5],
            dst_controller_address="10.0.0.2:47700",
            dst_units=["dst0"] * 8,
        )
        assert status == "accepted", err
        assert captured["dst_window_blocks"] == [4, 0]

        # Windowed request without draft -> [4].
        assert worker._stage3_dst_window_blocks_kwarg(
            "dst-win", [TAG_MM3_PACKED], [6]
        ) == {"dst_window_blocks": [4]}
        # Small count <= window or non-windowed req -> omitted completely.
        assert (
            worker._stage3_dst_window_blocks_kwarg(
                "dst-win", [TAG_MM3_PACKED, TAG_MM3_DRAFT_PACKED], [4, 2]
            )
            == {}
        )
        assert (
            worker._stage3_dst_window_blocks_kwarg(
                "dst-nonwin", [TAG_MM3_PACKED, TAG_MM3_DRAFT_PACKED], [6, 2]
            )
            == {}
        )

    @pytest.mark.parametrize("supported", [True, False])
    @pytest.mark.parametrize("draft_swa_cap", [True, False])
    def test_consumer_admit_wires_window_srpt_and_capability_gate(
        self, monkeypatch, supported: bool, draft_swa_cap: bool
    ):
        """Production ``_admit_raiden_minimax_kv_cache`` consumer path wires
        SRPT, ``dst_window_blocks``, ``sync_unpack``, and clamps windowing to 0
        when ``tpu-sync`` lacks ``SUPPORTS_DST_WINDOW_BLOCKS``."""
        from vllm.v1.kv_cache_interface import (
            FullAttentionSpec,
            KVCacheConfig,
            KVCacheGroupSpec,
            MLAAttentionSpec,
            UniformTypeKVCacheSpecs,
        )

        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
            TAG_MM3_DRAFT,
        )
        from vllm_torchtpu.offload.raiden_staging import STAGING_LANES

        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_WIRE_DMA", "0")
        monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "1" if draft_swa_cap else "0")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS", "64")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_LOAD_SRPT_CREDIT_PAGES", "256")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_LOAD_WIRE_CAP_PAGES", "512")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_LOAD_MIN_INFLIGHT_REQS", "5")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_LOAD_FLOOR_MAX_PAGES", "1024")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_LOAD_SMALL_BYPASS_PAGES", "16")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_LOAD_SMALL_BYPASS_HEADROOM_PAGES", "64")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_LOAD_SRPT_MAX_WAIT_S", "0.75")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_SYNC_UNPACK", "1" if supported else "0")
        monkeypatch.delenv("TPU_RAIDEN_INLINE_LOAD", raising=False)
        monkeypatch.setattr(tc, "_dst_window_blocks_supported", lambda: supported)

        cfg = minimax_m3_vllm_config(
            is_producer=False, block_size=128, dcp_size=8, packed_staging_rows=128
        )
        cfg.kv_transfer_config.kv_connector_extra_config["draft_kv_swa_cap"] = (
            draft_swa_cap
        )
        caches = minimax_m3_named_kv_caches(
            num_blocks=16, num_layers=1, num_draft_layers=2
        )
        raw_manifest = build_minimax_m3_pool_manifest(
            named_kv_caches=caches, raw_tensors=(), block_size_tokens=128
        )
        target_raw_bytes = sum(
            raw_manifest.storages[p.storage_index][0].numel()
            * raw_manifest.storages[p.storage_index].element_size()
            for p in raw_manifest.pools
            if p.tag != TAG_MM3_DRAFT
        )
        draft_raw_bytes = sum(
            raw_manifest.storages[p.storage_index][0].numel()
            * raw_manifest.storages[p.storage_index].element_size()
            for p in raw_manifest.pools
            if p.tag == TAG_MM3_DRAFT
        )
        leaves_map = {
            "model.layers.0.self_attn": MLAAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=target_raw_bytes // 128,
                dtype=torch.uint8,
            ),
            "draft.layers.0.self_attn": FullAttentionSpec(
                block_size=128,
                num_kv_heads=1,
                head_size=draft_raw_bytes // (2 * 128),
                dtype=torch.uint8,
                sliding_window=4096,
            ),
        }
        kv_cfg = KVCacheConfig(
            num_blocks=16,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    list(leaves_map),
                    UniformTypeKVCacheSpecs(block_size=128, kv_cache_specs=leaves_map),
                )
            ],
        )
        worker = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
        worker.vllm_config = cfg
        worker.is_producer = False
        worker.dp_rank = 0
        worker.tp_size = 8
        worker._stage3_kimi = False
        worker._stage3_all_gather = tc.ShmObjectAllGather()
        worker._raiden_transfer_engine = None
        worker.named_kv_caches = caches

        class _FakeStaging:
            def __init__(
                self, pools, *, num_blocks, rows, device, dma=False, wide=None
            ):
                self.row_bytes = 4096
                self.tensor = torch.zeros(
                    (rows, self.row_bytes // STAGING_LANES, STAGING_LANES),
                    dtype=torch.int8,
                )

            def precompile(self, *, max_pairs=None):
                return None

        monkeypatch.setattr(
            "vllm_torchtpu.offload.raiden_staging.StagingBuffer", _FakeStaging
        )
        monkeypatch.setattr(
            "vllm_torchtpu.utils.synchronize_tensors", lambda _t, wait=True: None
        )
        monkeypatch.setattr(
            "vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest."
            "materialize_storages",
            lambda _m: None,
        )
        monkeypatch.setattr(
            tc, "_resolved_reshard_controller_address", lambda _dp: "127.0.0.1:9999"
        )
        worker._maybe_host_reshard_store = lambda: None
        worker._max_request_blocks = lambda: 16
        worker._raiden_minimax_admission_topology = lambda: "1P1D_TP8_DCP8"
        worker._construct_raiden_transfer_engine = lambda _s, num_slots=1: MagicMock()
        worker._register_raiden_pools = lambda *_a, **_kw: {}
        worker._register_raiden_stage3_work_unit = lambda **_kw: {}

        fake_runner = SimpleNamespace(
            kv_cache_config=kv_cfg,
            kv_cache_raw_tensors=(),
            translate_draft_hbm_block_ids=lambda ids, _ctx: list(ids),
        )
        worker._admit_raiden_minimax_kv_cache(fake_runner)
        admitted = worker._stage3_packed
        assert admitted is not None
        assert admitted.load_srpt_credit_pages == 256
        assert admitted.load_wire_cap_pages == 512
        assert admitted.load_min_inflight_reqs == 5
        assert admitted.load_floor_max_pages == 1024
        assert admitted.load_small_bypass_pages == 16
        assert admitted.load_small_bypass_headroom_pages == 64
        assert admitted.load_srpt_max_wait_s == 0.75
        assert admitted.dst_window_blocks == (64 if supported else 0)
        assert admitted.sync_unpack is supported
        if draft_swa_cap:
            assert admitted.draft_rows is not None
            first_draft = admitted.draft_rows.take(1)
            assert first_draft == ([127] if supported else [0])
        else:
            assert admitted.draft_rows is None

        # Producer admission MUST leave consumer-only load admission bounds at 0
        # even when those env vars are set.
        prod_cfg = minimax_m3_vllm_config(
            is_producer=True, block_size=128, dcp_size=8, packed_staging_rows=128
        )
        prod_cfg.kv_transfer_config.kv_connector_extra_config["draft_kv_swa_cap"] = (
            draft_swa_cap
        )
        prod_worker = tc.TPURaidenConnectorWorker.__new__(tc.TPURaidenConnectorWorker)
        prod_worker.vllm_config = prod_cfg
        prod_worker.is_producer = True
        prod_worker.dp_rank = 0
        prod_worker._stage3_all_gather = tc.ShmObjectAllGather()
        prod_worker._raiden_transfer_engine = None
        prod_worker.named_kv_caches = caches
        prod_worker._maybe_host_reshard_store = lambda: None
        prod_worker._max_request_blocks = lambda: 16
        prod_worker._raiden_minimax_admission_topology = lambda: "1P1D_TP8_DCP8"
        prod_worker._construct_raiden_transfer_engine = lambda _s, num_slots=1: (
            MagicMock()
        )
        prod_worker._register_raiden_pools = lambda *_a, **_kw: {}
        prod_worker._register_raiden_stage3_work_unit = lambda **_kw: {}
        prod_worker._admit_raiden_minimax_kv_cache(fake_runner)
        prod_admitted = prod_worker._stage3_packed
        assert prod_admitted is not None
        assert prod_admitted.load_srpt_credit_pages == 0
        assert prod_admitted.load_wire_cap_pages == 0
        assert prod_admitted.load_min_inflight_reqs == 0
        assert prod_admitted.load_floor_max_pages == 0
        assert prod_admitted.load_small_bypass_pages == 0
        assert prod_admitted.load_small_bypass_headroom_pages == 0

    def test_producer_sender_failure_quarantines_send_rows_until_ttl(self, monkeypatch):
        now_box = [3000.0]
        monkeypatch.setattr(ps.time, "time", lambda: now_box[0])
        monkeypatch.setattr(tc.time, "time", lambda: now_box[0])
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS", "64")
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 8)

        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(is_producer=True, packed_staging_rows=4)
        )
        worker._pd_send_results = tc.RaidenSendResults()
        worker.tp_rank = 0
        worker.tp_size = 8
        worker._stage3_row_geometry = {
            TAG_MM3_PACKED: (4096 * 16, 4096 * 16),
            TAG_MM3_DRAFT_PACKED: (4096 * 4, 4096 * 4),
        }
        worker._raiden_work_unit = "unit-0"
        worker._raiden_controller_address = "10.0.0.1:47700"
        fake_facade = MagicMock()
        fake_facade.get_request_block_status = None
        worker._raiden_controller_facade = fake_facade
        worker._raiden_transfer_engine = MagicMock()
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])

        packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(),
            rows=StagingRows(4),
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=MagicMock(),
            draft_rows=StagingRows(4),
            draft_sliding_window=512,
        )
        worker._stage3_packed = packed
        monkeypatch.setattr(packed, "sync_staging", lambda: None)
        monkeypatch.setattr(worker, "_stage3_packed_reclaim_delay_s", lambda: 45.0)

        meta = TPUConnectorMetadata()
        meta.reqs_to_send["S_ok"] = SendMeta(
            uuid=301, local_block_ids=[0, 1], num_tokens=1024, expiration_time=9e9
        )
        meta.reqs_to_send["S_fail"] = SendMeta(
            uuid=302, local_block_ids=[2, 3], num_tokens=1024, expiration_time=9e9
        )
        meta.reqs_to_send["S_wait"] = SendMeta(
            uuid=303, local_block_ids=[4, 5], num_tokens=1024, expiration_time=9e9
        )
        worker._register_stage3_request_row_spans(meta)
        assert packed.rows.num_free == 0
        assert packed.draft_rows is not None and packed.draft_rows.num_free == 2
        assert list(packed.pending_send_ids) == ["S_wait"]

        # S_fail reports native sender failure (3rd poll_stats tuple). Its rows
        # MUST be quarantined (not freed!) so S_wait stays queued.
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], ["S_fail"])
        done_send, _ = worker.get_finished()
        assert done_send == {"S_fail"}
        assert "S_fail" in packed.send_quarantined
        assert "S_fail" in packed.draft_send_quarantined
        assert packed.rows.num_free == 0
        assert packed.draft_rows.num_free == 2
        assert list(packed.pending_send_ids) == ["S_wait"]

        # S_ok succeeds cleanly -> releases its 2 rows immediately, letting
        # S_wait drain right away while S_fail's 2 rows stay quarantined.
        worker._raiden_transfer_engine.poll_stats.return_value = (["S_ok"], [], [])
        done_send, _ = worker.get_finished()
        assert done_send == {"S_ok"}
        assert "S_ok" not in packed.send_quarantined
        assert "S_fail" in packed.send_quarantined
        assert not packed.pending_send_ids
        assert "S_wait" in packed.send_rows
        assert packed.rows.num_free == 0

        # Once S_fail's quarantine TTL elapses, next poll reclaims its rows.
        now_box[0] += 46.0
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], [])
        worker.get_finished()
        assert not packed.send_quarantined
        assert not packed.draft_send_quarantined
        assert packed.rows.num_free == 2
        assert packed.draft_rows.num_free == 3

        # Decode alone picks the window, so a Prefill that leaves its own knob
        # unset must quarantine failed rows too.
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS", "0")
        worker._raiden_transfer_engine.poll_stats.return_value = ([], [], ["S_wait"])
        done_send, _ = worker.get_finished()
        assert done_send == {"S_wait"}
        assert "S_wait" in packed.send_quarantined
        assert "S_wait" in packed.draft_send_quarantined
        assert packed.rows.num_free == 2
        assert packed.draft_rows.num_free == 3

    def test_windowed_reclaim_delay_covers_raiden_chain_budget(self, monkeypatch):
        """Failure quarantine floors the pre-session hold to Raiden's 290s
        sub-plan chain dispatch bound: always on the producer, which cannot see
        Decode's window, and only when windowing on the consumer."""
        monkeypatch.setenv("TPU_P2P_WAIT_PULL_TIMEOUT", "60")
        # Producer: max(120, 290) + 60 = 350s even with its own knob at 0.
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS", "0")
        prod = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
        prod.is_producer = True
        prod._stage3_packed = None
        assert prod._stage3_packed_reclaim_delay_s() == 350.0

        # Unwindowed consumer: registry_ttl(120) + pull_timeout(60) = 180s.
        cons = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
        cons.is_producer = False
        cons._stage3_packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(8),
            dst_window_blocks=0,
        )
        assert cons._stage3_packed_reclaim_delay_s() == 180.0

        # Windowing enabled: max(120, 290) + 60 = 350s on both sides.
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS", "64")
        assert prod._stage3_packed_reclaim_delay_s() == 350.0
        cons._stage3_packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(8),
            dst_window_blocks=64,
        )
        assert cons._stage3_packed_reclaim_delay_s() == 350.0

    def test_wave5c_env_vars_excluded_from_compile_cache(self):
        from vllm_torchtpu.compilation import tpu_compiler

        for var in (
            "TPU_RAIDEN_STAGE3_DST_WINDOW_BLOCKS",
            "TPU_RAIDEN_STAGE3_LOAD_FLOOR_MAX_PAGES",
            "TPU_RAIDEN_STAGE3_LOAD_MIN_INFLIGHT_REQS",
            "TPU_RAIDEN_STAGE3_LOAD_SMALL_BYPASS_HEADROOM_PAGES",
            "TPU_RAIDEN_STAGE3_LOAD_SMALL_BYPASS_PAGES",
            "TPU_RAIDEN_STAGE3_LOAD_SRPT_CREDIT_PAGES",
            "TPU_RAIDEN_STAGE3_LOAD_SRPT_MAX_WAIT_S",
            "TPU_RAIDEN_STAGE3_LOAD_WIRE_CAP_PAGES",
            "TPU_RAIDEN_STAGE3_PACKED_RETRY_MAX_INTERVAL_S",
            "TPU_RAIDEN_STAGE3_SYNC_UNPACK",
        ):
            assert var in tpu_compiler._TPU_COMPILE_ENV_IGNORED

    def test_wire_floor_small_bypass_and_urgent_starvation_guard(self, monkeypatch):
        """Concurrency floor (min_inflight_reqs + floor_max_pages), dedicated
        small-load bypass headroom, urgent-load starvation guard, stale
        exclusion, and negative-bound validation."""
        now_box = [4000.0]
        monkeypatch.setattr(ps.time, "time", lambda: now_box[0])

        # 0) Negative bounds fail fast at init.
        for bad_kw in (
            {"load_min_inflight_reqs": -1},
            {"load_floor_max_pages": -1},
            {"load_small_bypass_pages": -1},
            {"load_small_bypass_headroom_pages": -1},
        ):
            with pytest.raises(ValueError, match="non-negative"):
                PackedStage3StagingController(
                    tag=TAG_MM3_PACKED,
                    staging=MagicMock(pools=["p0"]),
                    rows=StagingRows(64),
                    **bad_kw,
                )

        # 1) min_inflight_reqs admits past wire_cap up to floor_max_pages,
        # refuses candidates exceeding floor_max_pages, and drops stale loads
        # from both wire_inflight and active_wire_reqs.
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(800),
            load_srpt_credit_pages=256,
            load_wire_cap_pages=128,
            load_min_inflight_reqs=3,
            load_floor_max_pages=300,
            load_srpt_max_wait_s=0.5,
        )
        blocks = {
            "A": list(range(150)),
            "BIG_OVER": list(range(160)),
            "D": list(range(40)),
            "E": list(range(10)),
            "B": list(range(80)),
        }
        ctrl.enqueue_load(
            req_id="A",
            req_meta=self._load_meta(num_tokens=150 * 512),
            local_blocks=blocks["A"],
            synchronous=False,
        )
        out: list[str] = []
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: out.append(rid),
        )
        assert out == ["A"]

        # BIG_OVER(160) would push 150 + 160 = 310 > floor_max(300) -> blocked.
        ctrl.enqueue_load(
            req_id="BIG_OVER",
            req_meta=self._load_meta(num_tokens=160 * 512),
            local_blocks=blocks["BIG_OVER"],
            synchronous=False,
        )
        out.clear()
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: out.append(rid),
        )
        assert out == []

        # E(10) and D(40) fit floor_max(300) and raise active_wire_reqs 1->3;
        # B(80) then stops because active_wire_reqs == min_inflight_reqs (3).
        for rid in ("B", "D", "E"):
            ctrl.enqueue_load(
                req_id=rid,
                req_meta=self._load_meta(num_tokens=len(blocks[rid]) * 512),
                local_blocks=blocks[rid],
                synchronous=False,
            )
        out.clear()
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: out.append(rid),
        )
        assert out == ["E", "D"]

        # Past wire_stale_s (4.0s), A/E/D become stale -> both wire_inflight
        # and active_wire_reqs drop to 0, letting urgent BIG_OVER dispatch.
        now_box[0] += 4.1
        out.clear()
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: out.append(rid),
        )
        assert out == ["BIG_OVER", "B"]

        # 2) Dedicated small_bypass admits <=16p loads past wire_cap + floor
        # up to small_wire_inflight + need <= small_headroom, and refuses
        # loads exceeding either small_bypass_pages or small_headroom.
        ctrl_sb = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(800),
            load_srpt_credit_pages=256,
            load_wire_cap_pages=128,
            load_min_inflight_reqs=2,
            load_floor_max_pages=200,
            load_small_bypass_pages=16,
            load_small_bypass_headroom_pages=24,
            load_srpt_max_wait_s=0.5,
        )
        sb_blocks = {
            "L1": list(range(150)),
            "L2": list(range(50)),
            "S1": list(range(10)),
            "S2": list(range(12)),
            "S3": list(range(8)),
            "M1": list(range(20)),
        }
        for rid in ("L1", "L2"):
            ctrl_sb.enqueue_load(
                req_id=rid,
                req_meta=self._load_meta(num_tokens=len(sb_blocks[rid]) * 512),
                local_blocks=sb_blocks[rid],
                synchronous=False,
            )
        sb_out: list[str] = []
        ctrl_sb.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=sb_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: sb_out.append(rid),
        )
        assert sb_out == ["L2", "L1"]  # wire=200 >= 128, reqs=2 >= 2

        # Must-fail size control: M1(20) fits headroom(24) alone, so only the
        # small_bypass_pages(16) size check rejects it.
        ctrl_sb.enqueue_load(
            req_id="M1",
            req_meta=self._load_meta(num_tokens=20 * 512),
            local_blocks=sb_blocks["M1"],
            synchronous=False,
        )
        sb_out.clear()
        ctrl_sb.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=sb_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: sb_out.append(rid),
        )
        assert sb_out == []

        for rid in ("S1", "S2", "S3"):
            ctrl_sb.enqueue_load(
                req_id=rid,
                req_meta=self._load_meta(num_tokens=len(sb_blocks[rid]) * 512),
                local_blocks=sb_blocks[rid],
                synchronous=False,
            )
        sb_out.clear()
        ctrl_sb.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=sb_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: sb_out.append(rid),
        )
        # S3(8) -> small=8, S1(10) -> small=18; S2(12) -> 30 > 24 refused.
        assert sb_out == ["S3", "S1"]

        # Second drain must still account for in-flight S3(8)+S1(10)=18 so
        # S2(12) (18+12=30 > 24) stays blocked across drains.
        sb_out.clear()
        ctrl_sb.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=sb_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: sb_out.append(rid),
        )
        assert sb_out == []

        # 3) Anti-starvation guard: when an older large load is urgent and
        # cannot fit floor_max, NEITHER floor NOR small_bypass may admit
        # non-urgent smaller traffic ahead of it.
        ctrl_guard = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(800),
            load_srpt_credit_pages=256,
            load_wire_cap_pages=128,
            load_min_inflight_reqs=3,
            load_floor_max_pages=250,
            load_small_bypass_pages=16,
            load_small_bypass_headroom_pages=64,
            load_srpt_max_wait_s=0.5,
        )
        g_blocks = {
            "W1": list(range(150)),
            "BIG_URG": list(range(120)),
            "MED_FRESH": list(range(50)),
            "TINY_FRESH": list(range(8)),
        }
        ctrl_guard.enqueue_load(
            req_id="W1",
            req_meta=self._load_meta(num_tokens=150 * 512),
            local_blocks=g_blocks["W1"],
            synchronous=False,
        )
        g_out: list[str] = []
        ctrl_guard.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=g_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: g_out.append(rid),
        )
        assert g_out == ["W1"]

        ctrl_guard.enqueue_load(
            req_id="BIG_URG",
            req_meta=self._load_meta(num_tokens=120 * 512),
            local_blocks=g_blocks["BIG_URG"],
            synchronous=False,
        )
        now_box[0] += 0.6  # BIG_URG is now urgent (>= 0.5s)
        for rid in ("MED_FRESH", "TINY_FRESH"):
            ctrl_guard.enqueue_load(
                req_id=rid,
                req_meta=self._load_meta(num_tokens=len(g_blocks[rid]) * 512),
                local_blocks=g_blocks[rid],
                synchronous=False,
            )
        g_out.clear()
        ctrl_guard.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=g_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: g_out.append(rid),
        )
        assert g_out == []

        # Positive control: an urgent load that DOES fit floor dispatches right
        # away (even above wire_cap).
        ctrl_urg_fit = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(800),
            load_srpt_credit_pages=256,
            load_wire_cap_pages=128,
            load_min_inflight_reqs=3,
            load_floor_max_pages=250,
            load_small_bypass_pages=16,
            load_small_bypass_headroom_pages=64,
            load_srpt_max_wait_s=0.5,
        )
        uf_blocks = {
            "W1": list(range(150)),
            "MED_URG": list(range(80)),
            "TINY_FRESH": list(range(8)),
        }
        ctrl_urg_fit.enqueue_load(
            req_id="W1",
            req_meta=self._load_meta(num_tokens=150 * 512),
            local_blocks=uf_blocks["W1"],
            synchronous=False,
        )
        ctrl_urg_fit.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=uf_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda *_a: None,
        )
        ctrl_urg_fit.enqueue_load(
            req_id="MED_URG",
            req_meta=self._load_meta(num_tokens=80 * 512),
            local_blocks=uf_blocks["MED_URG"],
            synchronous=False,
        )
        now_box[0] += 0.6
        ctrl_urg_fit.enqueue_load(
            req_id="TINY_FRESH",
            req_meta=self._load_meta(num_tokens=8 * 512),
            local_blocks=uf_blocks["TINY_FRESH"],
            synchronous=False,
        )
        uf_out: list[str] = []
        ctrl_urg_fit.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=uf_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: uf_out.append(rid),
        )
        assert uf_out == ["MED_URG", "TINY_FRESH"]

        # Positive control: when active_wire_reqs == min_inflight_reqs (floor
        # saturated), an urgent small load still bypasses via small_bypass.
        ctrl_urg_sb = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(800),
            load_srpt_credit_pages=256,
            load_wire_cap_pages=128,
            load_min_inflight_reqs=1,
            load_floor_max_pages=250,
            load_small_bypass_pages=16,
            load_small_bypass_headroom_pages=64,
            load_srpt_max_wait_s=0.5,
        )
        usb_blocks = {"W1": list(range(150)), "SMALL_URG": list(range(10))}
        ctrl_urg_sb.enqueue_load(
            req_id="W1",
            req_meta=self._load_meta(num_tokens=150 * 512),
            local_blocks=usb_blocks["W1"],
            synchronous=False,
        )
        ctrl_urg_sb.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=usb_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda *_a: None,
        )
        ctrl_urg_sb.enqueue_load(
            req_id="SMALL_URG",
            req_meta=self._load_meta(num_tokens=10 * 512),
            local_blocks=usb_blocks["SMALL_URG"],
            synchronous=False,
        )
        now_box[0] += 0.6
        usb_out: list[str] = []
        ctrl_urg_sb.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids=usb_blocks,
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, *_a: usb_out.append(rid),
        )
        assert usb_out == ["SMALL_URG"]


class TestStage3SyncUnpack:
    """TP-synchronized Stage-3 packed unpack (TPU_RAIDEN_STAGE3_SYNC_UNPACK)."""

    @staticmethod
    def _make_pair(
        monkeypatch, *, rows: int = 16, dst_window_blocks: int = 0
    ) -> tuple[
        PackedStage3StagingController, PackedStage3StagingController, list[bool]
    ]:
        fence_retired = [False]
        monkeypatch.setattr(ps, "synchronize_tensors", lambda pools, wait=True: None)
        monkeypatch.setattr(ps, "record_fence_event", lambda: "evt")
        monkeypatch.setattr(ps, "event_is_retired", lambda _e: fence_retired[0])
        r0 = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(rows),
            dst_window_blocks=dst_window_blocks,
            sync_unpack=True,
        )
        r1 = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p1"]),
            rows=StagingRows(rows),
            dst_window_blocks=dst_window_blocks,
            sync_unpack=True,
        )
        return r0, r1, fence_retired

    @staticmethod
    def _run_symmetric_exchange(
        ctrls: list[PackedStage3StagingController],
        call_rank: Any,
    ) -> list[Any]:
        """Run ``call_rank(rank)`` concurrently on all ranks with a real
        barrier-backed ``_all_gather`` that exchanges each rank's actual
        payload (never ignoring ``obj``)."""
        import threading

        world_size = len(ctrls)
        barrier = threading.Barrier(world_size)
        slot: list[Any] = [None] * world_size

        def _make_gather(rank: int):
            def _gather(_group: Any, obj: Any) -> list[Any]:
                slot[rank] = obj
                barrier.wait(timeout=5.0)
                gathered = list(slot)
                barrier.wait(timeout=5.0)
                return gathered

            return _gather

        for rank, ctrl in enumerate(ctrls):
            ctrl._all_gather = _make_gather(rank)  # type: ignore[assignment]

        results: list[Any] = [None] * world_size
        errors: list[BaseException] = []

        def _runner(rank: int) -> None:
            try:
                results[rank] = call_rank(rank)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        threads = [
            threading.Thread(target=_runner, args=(r,)) for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "symmetric TP exchange deadlocked"
        if errors:
            raise errors[0]
        return results

    @classmethod
    def _sync_pair(
        cls,
        r0: PackedStage3StagingController,
        r1: PackedStage3StagingController,
        *,
        reclaim_delay_s: float = 60.0,
    ) -> None:
        """Runs one real barrier-backed 2-rank SHM all-gather step."""

        class _Grp:
            world_size = 2

        ctrls = [r0, r1]
        cls._run_symmetric_exchange(
            ctrls,
            lambda rank: ctrls[rank].sync_consumer_retirements(
                tp_group=_Grp(), tp_rank=rank, reclaim_delay_s=reclaim_delay_s
            ),
        )

    @staticmethod
    def _make_worker_pair(
        monkeypatch, *, rows: int = 8, overlap: bool = True
    ) -> tuple[list[TPURaidenConnectorWorker], list[MagicMock], list[bool]]:
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "2")
        monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "2")
        monkeypatch.setenv(
            "TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN", "1" if overlap else "0"
        )

        fence_retired = [True]
        monkeypatch.setattr(ps, "synchronize_tensors", lambda pools, wait=True: None)
        monkeypatch.setattr(ps, "record_fence_event", lambda: "evt")
        monkeypatch.setattr(ps, "event_is_retired", lambda _e: fence_retired[0])

        class _Grp:
            world_size = 2

        workers: list[TPURaidenConnectorWorker] = []
        engines: list[MagicMock] = []
        for rank in (0, 1):
            monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda r=rank: r)
            monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 2)
            w = TPURaidenConnectorWorker(
                minimax_m3_vllm_config(
                    is_producer=False, tp_size=2, packed_staging_rows=rows
                )
            )
            w.tp_rank = rank
            w.tp_size = 2
            eng = MagicMock()
            eng.poll_stats.return_value = ([], [], [])
            w._raiden_transfer_engine = eng
            w._stage3_tp_group = lambda: _Grp()  # type: ignore[method-assign]
            w._stage3_packed = PackedStage3StagingController(
                tag=TAG_MM3_PACKED,
                staging=MagicMock(pools=[f"p{rank}"]),
                rows=StagingRows(rows),
                sync_unpack=True,
            )
            workers.append(w)
            engines.append(eng)
        return workers, engines, fence_retired

    @staticmethod
    def _arm_worker_req(
        workers: list[TPURaidenConnectorWorker], req_id: str, blocks: list[int]
    ) -> list[int]:
        assert workers[0]._stage3_packed is not None
        dst = workers[0]._stage3_packed.rows.take(len(blocks))
        assert dst is not None
        for w in workers:
            assert w._stage3_packed is not None
            w._stage3_packed.recv_rows[req_id] = list(dst)
            w._load_block_ids[req_id] = list(blocks)
            w._stage3_submitted_loads[req_id] = 777
            w._stage3_submitted_load_tokens[req_id] = len(blocks) * 512
            w._stage3_controller_accepted.add(req_id)
            w._stage3_source_req_ids[req_id] = f"src-{req_id}"
            w._stage3_destination_req_ids[f"src-{req_id}"] = req_id
        return dst

    def test_sync_unpack_waits_for_slowest_rank_and_unpacks_in_lockstep(
        self, monkeypatch
    ):
        r0, r1, fence_retired = self._make_pair(monkeypatch, rows=16)
        blocks = {"reqA": [10, 11, 12]}
        dst_rows = r0.rows.take(3)
        assert dst_rows is not None
        r0.recv_rows["reqA"] = list(dst_rows)
        r1.recv_rows["reqA"] = list(dst_rows)

        # Step 1: only r1 completes wire receipt; neither rank may unpack yet.
        b_done, b_fail, p_done, p_fail = r1.record_wire_outcomes(
            tp_rank=1,
            done_recving=["reqA"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        )
        assert (b_done, b_fail, p_done, p_fail) == (["reqA"], [], [], [])
        assert "reqA" not in r1.pending_local_active_loads(1)
        assert "reqA" in r0.pending_local_active_loads(0)
        assert r0.staging.unpack.call_count == 0
        assert r1.staging.unpack.call_count == 0

        self._sync_pair(r0, r1)
        assert r0.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == ([], [], [])
        assert r1.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == ([], [], [])
        assert r0.staging.unpack.call_count == 0
        assert r1.staging.unpack.call_count == 0
        # After gather, r1 is still excluded from wire-active loads.
        assert "reqA" not in r1.pending_local_active_loads(1)
        assert "reqA" in r0.pending_local_active_loads(0)

        # Step 2: r0 finishes wire receipt; both ranks unpack on the same step.
        assert r0.record_wire_outcomes(
            tp_rank=0,
            done_recving=["reqA"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        ) == (["reqA"], [], [], [])
        self._sync_pair(r0, r1)
        assert r0.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == (["reqA"], [], [])
        assert r1.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == (["reqA"], [], [])
        assert r0.staging.unpack.call_count == 1
        assert r1.staging.unpack.call_count == 1
        assert r0.staging.unpack.call_args.args == (dst_rows, [10, 11, 12])
        assert r1.staging.unpack.call_args.args == (dst_rows, [10, 11, 12])
        assert r0.rows.num_free == 13

        # Step 3: fence retires -> next sync returns rows cleanly.
        fence_retired[0] = True
        self._sync_pair(r0, r1)
        assert r0.rows.num_free == 16
        assert not r0.recv_rows and not r1.recv_rows

    def test_sync_unpack_failure_precedence_and_uncertain_quarantine(self, monkeypatch):
        """Failure beats done if both appear on the same poll, and
        expired_uncertain quarantines rows even with dst_window_blocks=0."""
        r0, r1, _ = self._make_pair(monkeypatch, rows=16, dst_window_blocks=0)
        rows_b = r0.rows.take(2)
        rows_u = r0.rows.take(3)
        assert rows_b is not None and rows_u is not None
        for ctrl in (r0, r1):
            ctrl.recv_rows["reqBoth"] = list(rows_b)
            ctrl.recv_rows["reqUnc"] = list(rows_u)

        # reqBoth appears in BOTH done_recving and failed_recving on r1.
        b_done, b_fail, _, _ = r1.record_wire_outcomes(
            tp_rank=1,
            done_recving=["reqBoth", "reqUnc"],
            failed_recving=["reqBoth"],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        )
        assert b_fail == ["reqBoth"]
        assert b_done == ["reqUnc"]
        # reqUnc expires uncertain on r0 while reqBoth completes normally.
        r0.record_wire_outcomes(
            tp_rank=0,
            done_recving=["reqBoth"],
            failed_recving=["reqUnc"],
            expired_uncertain={"reqUnc"},
            finished_loads_pending_cleanup=set(),
        )
        self._sync_pair(r0, r1, reclaim_delay_s=90.0)
        blocks = {"reqBoth": [0, 1], "reqUnc": [2, 3, 4]}
        assert r0.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == ([], ["reqBoth", "reqUnc"], [])
        assert r1.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == ([], ["reqBoth", "reqUnc"], [])
        assert r0.staging.unpack.call_count == 0
        assert r1.staging.unpack.call_count == 0
        assert "reqUnc" in r0.quarantined
        assert "reqBoth" not in r0.quarantined
        assert r0.rows.num_free == 13  # 16 - 3 quarantined
        assert r0.recv_rows == r1.recv_rows == {}

    def test_sync_unpack_mixed_failure_skips_unpack_and_quarantines_windowed(
        self, monkeypatch
    ):
        r0, r1, _ = self._make_pair(monkeypatch, rows=16, dst_window_blocks=2)
        rows_w = r0.rows.take(4)
        rows_s = r0.rows.take(2)
        assert rows_w is not None and rows_s is not None
        for ctrl in (r0, r1):
            ctrl.recv_rows["reqW"] = list(rows_w)
            ctrl.recv_rows["reqS"] = list(rows_s)
            ctrl.windowed_reqs.add("reqW")

        # r1 sees wire success; r0 sees native failure on both.
        r1.record_wire_outcomes(
            tp_rank=1,
            done_recving=["reqW", "reqS"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        )
        r0.record_wire_outcomes(
            tp_rank=0,
            done_recving=[],
            failed_recving=["reqW", "reqS"],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        )
        self._sync_pair(r0, r1, reclaim_delay_s=90.0)
        blocks = {"reqW": [0, 1, 2, 3], "reqS": [4, 5]}
        assert r0.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == ([], ["reqS", "reqW"], [])
        assert r1.flush_synced_outcomes(
            finished_loads_pending_cleanup=set(), load_block_ids=blocks
        ) == ([], ["reqS", "reqW"], [])
        assert r0.staging.unpack.call_count == 0
        assert r1.staging.unpack.call_count == 0
        assert "reqW" in r0.quarantined
        assert "reqS" not in r0.quarantined
        assert r0.rows.num_free == 12  # 16 - 4 quarantined

    def test_sync_unpack_abort_mid_flight_and_post_sync_skips_unpack(self, monkeypatch):
        r0, r1, _ = self._make_pair(monkeypatch, rows=16)
        rows_a = r0.rows.take(2)
        rows_b = r0.rows.take(2)
        assert rows_a is not None and rows_b is not None
        for ctrl in (r0, r1):
            ctrl.recv_rows["reqA"] = list(rows_a)
            ctrl.recv_rows["reqB"] = list(rows_b)

        # Case A: r1 finished before abort ("done"); r0 finished after abort.
        r1.record_wire_outcomes(
            tp_rank=1,
            done_recving=["reqA"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        )
        r0.record_wire_outcomes(
            tp_rank=0,
            done_recving=["reqA"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup={"reqA"},
        )
        # Case B: both finished wire before abort, then abort arrives pre-flush.
        for rank, ctrl in ((0, r0), (1, r1)):
            ctrl.record_wire_outcomes(
                tp_rank=rank,
                done_recving=["reqB"],
                failed_recving=[],
                expired_uncertain=set(),
                finished_loads_pending_cleanup=set(),
            )
        self._sync_pair(r0, r1)
        assert "reqA" not in r0.recv_rows and "reqA" not in r1.recv_rows
        assert r0.rows.num_free == 14  # reqA freed immediately on sync

        blocks = {"reqA": [0, 1], "reqB": [2, 3]}
        assert r0.flush_synced_outcomes(
            finished_loads_pending_cleanup={"reqA", "reqB"}, load_block_ids=blocks
        ) == (["reqB"], [], ["reqA"])
        assert r1.flush_synced_outcomes(
            finished_loads_pending_cleanup={"reqA", "reqB"}, load_block_ids=blocks
        ) == (["reqB"], [], ["reqA"])
        assert r0.staging.unpack.call_count == 0
        assert r1.staging.unpack.call_count == 0
        # Next sync retires reqB's rows via local_retired.
        self._sync_pair(r0, r1)
        assert r0.rows.num_free == 16
        assert not r0.recv_rows and not r1.recv_rows

    def test_sync_unpack_worker_overlap_noforward_and_inline_guard(self, monkeypatch):
        """End-to-end 2-rank TPURaidenConnectorWorker test with real barrier
        gather covering overlap mode, no-forward mode, full row retirement, and
        the inline-load disable guard."""
        from vllm_torchtpu.distributed import utils as dist_utils

        monkeypatch.setenv("TPU_RAIDEN_STAGE3_SYNC_UNPACK", "1")
        monkeypatch.delenv("TPU_RAIDEN_INLINE_LOAD", raising=False)
        assert dist_utils.get_stage3_sync_unpack_enabled() is True
        monkeypatch.setenv("TPU_RAIDEN_INLINE_LOAD", "1")
        assert dist_utils.get_stage3_sync_unpack_enabled() is False
        monkeypatch.delenv("TPU_RAIDEN_INLINE_LOAD", raising=False)

        workers, engines, _ = self._make_worker_pair(monkeypatch, rows=8, overlap=True)
        ctrls = [w._stage3_packed for w in workers]
        assert ctrls[0] is not None and ctrls[1] is not None

        # Part 1: Overlap mode — rank 1 lands on step 1, rank 0 lands on step 2.
        self._arm_worker_req(workers, "req1", [1, 2])
        self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].overlap_stage3_load_drain(set())
        )
        engines[0].poll_stats.return_value = ([], [], [])
        engines[1].poll_stats.return_value = ([], ["src-req1"], [])
        assert workers[0].get_finished(set()) == (set(), set())
        assert workers[1].get_finished(set()) == (set(), set())
        assert ctrls[1].staging.unpack.call_count == 0

        # Step 2: rank 0 lands; still buffered until next sync.
        self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].overlap_stage3_load_drain(set())
        )
        engines[0].poll_stats.return_value = ([], ["src-req1"], [])
        engines[1].poll_stats.return_value = ([], [], [])
        assert workers[0].get_finished(set()) == (set(), set())
        assert workers[1].get_finished(set()) == (set(), set())
        assert ctrls[0].staging.unpack.call_count == 0

        # Step 3: overlap gather delivers rank 0's outcome -> lockstep unpack!
        self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].overlap_stage3_load_drain(set())
        )
        engines[0].poll_stats.return_value = ([], [], [])
        engines[1].poll_stats.return_value = ([], [], [])
        assert workers[0].get_finished(set()) == (set(), {"req1"})
        assert workers[1].get_finished(set()) == (set(), {"req1"})
        assert ctrls[0].staging.unpack.call_count == 1
        assert ctrls[1].staging.unpack.call_count == 1

        # Part 2: No-forward mode (no overlap call) — both ranks exchange real
        # payloads inside get_finished() (retiring req1 + unpacking req2).
        self._arm_worker_req(workers, "req2", [3, 4])
        engines[0].poll_stats.return_value = ([], ["src-req2"], [])
        engines[1].poll_stats.return_value = ([], ["src-req2"], [])
        res = self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].get_finished(set())
        )
        assert res == [(set(), {"req2"}), (set(), {"req2"})]
        assert ctrls[0].staging.unpack.call_count == 2
        assert ctrls[1].staging.unpack.call_count == 2
        assert ctrls[0].recv_rows == ctrls[1].recv_rows
        assert "req1" not in ctrls[0].recv_rows

        # Final no-forward sync retires req2 and returns all 8 staging rows.
        engines[0].poll_stats.return_value = ([], [], [])
        engines[1].poll_stats.return_value = ([], [], [])
        res = self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].get_finished(set())
        )
        assert res == [(set(), set()), (set(), set())]
        assert ctrls[0].recv_rows == ctrls[1].recv_rows == {}
        assert ctrls[0].rows.num_free == 8

    def test_sync_unpack_worker_failure_abort_and_sliced_cleanup(self, monkeypatch):
        """End-to-end 2-rank worker tests for mixed failure reporting, abort
        completion reporting, and post-sync sliced sibling unpack suppression."""
        workers, engines, _ = self._make_worker_pair(
            monkeypatch, rows=12, overlap=False
        )
        ctrls = [w._stage3_packed for w in workers]
        assert ctrls[0] is not None and ctrls[1] is not None

        # 1. Mixed failure: rank 1 succeeds, rank 0 fails -> both report failure
        # and surface failed block IDs; unpack is skipped and rows return.
        self._arm_worker_req(workers, "reqFail", [1, 2])
        engines[0].poll_stats.return_value = ([], [], ["src-reqFail"])
        engines[1].poll_stats.return_value = ([], ["src-reqFail"], [])
        out = self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].get_transfer_results(set())
        )
        for tr, w in zip(out, workers):
            assert tr.failed_recving == {"reqFail"}
            assert "reqFail" in tr.finished_recving
            assert w.get_block_ids_with_load_errors() == set()
        assert ctrls[0].staging.unpack.call_count == 0
        assert ctrls[1].staging.unpack.call_count == 0
        assert ctrls[0].recv_rows == ctrls[1].recv_rows == {}
        assert ctrls[0].rows.num_free == 12

        # 2. Aborted load: pending cleanup -> reported done, not failed, unpack
        # skipped, and rows return.
        self._arm_worker_req(workers, "reqAbort", [3, 4])
        for w in workers:
            w._stage3_finished_loads_pending_cleanup.add("reqAbort")
        engines[0].poll_stats.return_value = ([], ["src-reqAbort"], [])
        engines[1].poll_stats.return_value = ([], ["src-reqAbort"], [])
        out = self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].get_transfer_results(set())
        )
        for tr in out:
            assert tr.finished_recving == {"reqAbort"}
            assert tr.failed_recving == set()
        assert ctrls[0].staging.unpack.call_count == 0
        assert ctrls[1].staging.unpack.call_count == 0
        assert ctrls[0].recv_rows == ctrls[1].recv_rows == {}
        assert ctrls[0].rows.num_free == 12

        # 3. Sliced load post-sync cleanup race (overlap mode): slice 1 lands on
        # both ranks and syncs into synced_unpack_ready, then slice 0 fails
        # (marking sibling slice 1 in _stage3_finished_loads_pending_cleanup)
        # before flush_synced_outcomes runs -> slice 1 MUST NOT unpack.
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN", "1")
        self._arm_worker_req(workers, "reqBase#s0", [5, 6])
        self._arm_worker_req(workers, "reqBase#s1", [7, 8])
        for w in workers:
            w._load_block_ids["reqBase"] = [5, 6, 7, 8]
            w._stage3_recv_slices["reqBase"] = {"reqBase#s0", "reqBase#s1"}
            w._stage3_recv_slice_to_base["reqBase#s0"] = "reqBase"
            w._stage3_recv_slice_to_base["reqBase#s1"] = "reqBase"
            w._stage3_recv_slice_outcomes["reqBase"] = {}
        # Step 1: slice 1 finishes on wire on both ranks; buffered in overlap.
        self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].overlap_stage3_load_drain(set())
        )
        engines[0].poll_stats.return_value = ([], ["src-reqBase#s1"], [])
        engines[1].poll_stats.return_value = ([], ["src-reqBase#s1"], [])
        for w in workers:
            tr = w.get_transfer_results(set())
            assert tr.finished_recving == set() and tr.failed_recving == set()
        # Step 2: overlap gather promotes slice 1 into synced_unpack_ready, then
        # slice 0 fails before get_transfer_results flushes synced outcomes.
        self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].overlap_stage3_load_drain(set())
        )
        assert ctrls[0].synced_unpack_ready == ["reqBase#s1"]
        assert ctrls[1].synced_unpack_ready == ["reqBase#s1"]
        for w in workers:
            w._apply_stage3_recv_slice_outcome("reqBase#s0", failed=True)
            assert "reqBase#s1" in w._stage3_finished_loads_pending_cleanup
        engines[0].poll_stats.return_value = ([], [], [])
        engines[1].poll_stats.return_value = ([], [], [])
        for w in workers:
            tr = w.get_transfer_results(set())
            assert tr.finished_recving == tr.failed_recving == {"reqBase"}
        assert ctrls[0].staging.unpack.call_count == 0
        assert ctrls[1].staging.unpack.call_count == 0
        # Final overlap sync retires slice 1's rows cleanly (s0 was failed via
        # _apply_stage3_recv_slice_outcome directly, retire its staging rows).
        for ctrl in ctrls:
            ctrl.mark_local_retired("reqBase#s0")
        self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].overlap_stage3_load_drain(set())
        )
        assert ctrls[0].recv_rows == ctrls[1].recv_rows == {}
        assert ctrls[0].rows.num_free == 12

    def test_sync_unpack_worker_quarantines_uncertain_timeout(self, monkeypatch):
        """A load whose uncertain deadline passed on one rank fails on both, and
        its staging rows stay held because a late H2D may still land in them."""
        workers, engines, _ = self._make_worker_pair(monkeypatch, rows=8, overlap=False)
        ctrls = [w._stage3_packed for w in workers]
        assert ctrls[0] is not None and ctrls[1] is not None
        self._arm_worker_req(workers, "reqUnc", [1, 2])
        workers[0]._stage3_pending_controller_failures["reqUnc"] = 0.0
        engines[1].poll_stats.return_value = ([], ["src-reqUnc"], [])
        out = self._run_symmetric_exchange(
            ctrls, lambda r: workers[r].get_transfer_results(set())
        )
        for tr in out:
            assert tr.finished_recving == tr.failed_recving == {"reqUnc"}
        assert ctrls[1].staging.unpack.call_count == 0
        assert ctrls[0].recv_rows == ctrls[1].recv_rows == {}
        assert "reqUnc" in ctrls[0].quarantined
        assert ctrls[0].rows.num_free == 6

    def test_wire_active_loads_sync_unpack_rank_skew_and_synced_ready_exclusion(
        self, monkeypatch
    ):
        """Under sync_unpack, wire_active_loads keeps a load counted while any
        peer rank is still transferring (fixing rank-0 blindness while leaving
        pending_local_active_loads unchanged for inline wait), and drops it as
        soon as all ranks sync into synced_unpack_ready (fixing the 1-step
        phantom double-count before flush_synced_outcomes)."""
        now_box = [5000.0]
        monkeypatch.setattr(ps.time, "time", lambda: now_box[0])
        monkeypatch.setattr(ps, "synchronize_tensors", lambda pools, wait=True: None)
        monkeypatch.setattr(ps, "record_fence_event", lambda: "evt")
        monkeypatch.setattr(ps, "event_is_retired", lambda _e: False)

        ctrls = [
            PackedStage3StagingController(
                tag=TAG_MM3_PACKED,
                staging=MagicMock(pools=[f"p{r}"]),
                rows=StagingRows(400),
                load_srpt_credit_pages=128,
                load_wire_cap_pages=100,
                load_srpt_max_wait_s=0.5,
                sync_unpack=True,
            )
            for r in range(2)
        ]
        bcast_barrier = threading.Barrier(2)
        bcast_slot: list[Any] = [None]

        def _broadcast_object(obj: Any, src: int = 0) -> Any:
            if obj is not None:
                bcast_slot[0] = obj
            bcast_barrier.wait(timeout=5.0)
            val = bcast_slot[0]
            bcast_barrier.wait(timeout=5.0)
            return val

        tp_group = SimpleNamespace(world_size=2, broadcast_object=_broadcast_object)
        load_blocks = {"BIG": list(range(120)), "NEXT": list(range(30))}
        meta_next = SimpleNamespace(
            num_tokens=30 * 512,
            skip_tokens=0,
            has_draft=False,
        )
        # Arm BIG on both ranks (simulating rank-0 broadcast).
        rows_big = ctrls[0].rows.take(120)
        assert rows_big is not None
        for ctrl in ctrls:
            ctrl.recv_rows["BIG"] = list(rows_big)
            ctrl._load_dispatched_at["BIG"] = now_box[0]

        # Rank 0 finishes on the wire while Rank 1 is still transferring.
        ctrls[0].record_wire_outcomes(
            tp_rank=0,
            done_recving=["BIG"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        )
        self._run_symmetric_exchange(
            ctrls,
            lambda r: ctrls[r].sync_consumer_retirements(
                tp_group=tp_group, tp_rank=r, reclaim_delay_s=60.0
            ),
        )
        # Local inline-wait view drops BIG on rank 0, while wire_active_loads
        # keeps BIG counted because rank 1 has not landed yet.
        assert "BIG" not in ctrls[0].pending_local_active_loads(0)
        assert "BIG" in ctrls[0].wire_active_loads(0)
        assert "BIG" in ctrls[1].pending_local_active_loads(1)

        # Enqueue NEXT(30) on both ranks: MUST stay blocked while rank 1 lags.
        for ctrl in ctrls:
            ctrl.enqueue_load(
                req_id="NEXT",
                req_meta=meta_next,
                local_blocks=load_blocks["NEXT"],
                synchronous=False,
            )
        dispatched: list[list[str]] = [[], []]
        self._run_symmetric_exchange(
            ctrls,
            lambda r: ctrls[r].drain_pending_loads(
                tp_group=tp_group,
                tp_rank=r,
                aborted_req_ids=set(),
                load_block_ids=load_blocks,
                reclaim_delay_s=60.0,
                on_drop=lambda *_a: None,
                on_dispatch=lambda rid, *_a, rank=r: dispatched[rank].append(rid),
            ),
        )
        assert dispatched == [[], []]

        # Rank 1 finishes on the wire -> drain_pending_loads runs
        # sync_consumer_retirements internally, promoting BIG into
        # synced_unpack_ready (NOT yet flushed into unpacked_reqs). Because
        # wire_active_loads excludes synced_unpack_ready, NEXT MUST admit on
        # this exact same step without waiting for flush_synced_outcomes!
        ctrls[1].record_wire_outcomes(
            tp_rank=1,
            done_recving=["BIG"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
        )
        self._run_symmetric_exchange(
            ctrls,
            lambda r: ctrls[r].drain_pending_loads(
                tp_group=tp_group,
                tp_rank=r,
                aborted_req_ids=set(),
                load_block_ids=load_blocks,
                reclaim_delay_s=60.0,
                on_drop=lambda *_a: None,
                on_dispatch=lambda rid, *_a, rank=r: dispatched[rank].append(rid),
            ),
        )
        assert ctrls[0].synced_unpack_ready == ["BIG"]
        assert "BIG" in ctrls[0].recv_rows
        assert "BIG" not in ctrls[0].unpacked_reqs
        assert "BIG" not in ctrls[0].wire_active_loads(0)
        assert dispatched == [["NEXT"], ["NEXT"]]

        # Once flushed into unpacked_reqs (still in recv_rows while unpacking),
        # BIG must remain excluded from wire_active_loads.
        for ctrl in ctrls:
            ready, failed, aborted = ctrl.flush_synced_outcomes(
                finished_loads_pending_cleanup=set(),
                load_block_ids=load_blocks,
            )
            assert (ready, failed, aborted) == (["BIG"], [], [])
            ctrl.poll_unpacking()
        assert "BIG" in ctrls[0].recv_rows
        assert "BIG" in ctrls[0].unpacked_reqs
        assert ctrls[0].wire_active_loads(0) == {"NEXT"}

        # Must-fail control: with sync_unpack=False, wire_active_loads falls
        # back to local-rank pending_local_active_loads semantics.
        ctrl_nosync = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["p0"]),
            rows=StagingRows(200),
            sync_unpack=False,
        )
        ctrl_nosync.recv_rows["BIG"] = list(range(120))
        ctrl_nosync.rank_retirements["BIG"] = {0: True}
        assert "BIG" not in ctrl_nosync.wire_active_loads(0)
        assert "BIG" in ctrl_nosync.wire_active_loads(1)
