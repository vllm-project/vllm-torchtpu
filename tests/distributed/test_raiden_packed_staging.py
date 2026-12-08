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
    unpack_blocks_chunked,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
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

    pack_fn = make_pack_fn(layout, interpret=True)
    unpack_fn = make_unpack_fn(layout, interpret=True)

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
