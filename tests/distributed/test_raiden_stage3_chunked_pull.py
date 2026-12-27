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
"""CPU tests for the destination side of a chunked Stage-3 pull.

The producer publishes stage3_chunk_tokens (C) / stage3_chunk_count (N) and
registers chunk k as `(f"{req_id}.c{k}", uuid + k)`. The destination pulls
every chunk as its own transfer, paced per source controller, and reports
the request once, after every chunk has landed.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
from typing import Any
from unittest.mock import MagicMock

import pytest

from tests.distributed.raiden_test_utils import minimax_m3_vllm_config
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import chunk_plan
from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging as ps
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    PackedRowSegment,
    lower_packed_pipeline_spans,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PackedStage3StagingController,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    TAG_MM3_PACKED,
    PackedRowEntry,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnectorMetadata,
    TPURaidenConnectorWorker,
    _Stage3LoadMeta,
    _Stage3PendingSubmit,
)
from vllm_torchtpu.offload.raiden_staging import StagingRows

BLOCK = 1024  # destination logical block: 128-token pages x DCP 8
MIB = 1 << 20
# MiniMax M3.1 under the 8 x 7 + 4 PP8 partition, per 128-token page of one
# destination rank's packed row: 60 main layers (612 B/token) and 5 DSpark
# draft layers (1024 B/token) on the last stage.
_MAIN_PAGE = 612 * 128
_DRAFT_PAGE = 1024 * 128
_PARTITION = (8,) * 7 + (4,)
_PP7_BYTES_PER_TOKEN = 7568
SRC = "10.0.0.1:47700"


def _configure_env(monkeypatch) -> None:
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
    monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
    monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    monkeypatch.setenv("TPU_RAIDEN_DST_SHARDS", "8")
    for name in ("TPU_RAIDEN_INLINE_LOAD", "TPU_RAIDEN_STAGE3_OVERLAP_LOAD_DRAIN"):
        monkeypatch.delenv(name, raising=False)


def _meta(
    src: str,
    uuid: int,
    num_tokens: int,
    first_block: int = 100,
    chunk_tokens: int = 0,
    skip_tokens: int = 0,
) -> _Stage3LoadMeta:
    n_blocks = math.ceil(num_tokens / BLOCK) - skip_tokens // BLOCK
    return _Stage3LoadMeta(
        uuid=uuid,
        source_req_id=src,
        local_block_ids=list(range(first_block, first_block + n_blocks)),
        num_tokens=num_tokens,
        src_controller_address=SRC,
        src_job_name="prefill",
        src_engine_id="prefill-engine",
        src_data_replica_idx=0,
        src_parallelism=8,
        skip_tokens=skip_tokens,
        chunk_tokens=chunk_tokens,
    )


def _pp8_row() -> tuple[tuple[PackedRowEntry, ...], int, int]:
    entries, off = [], 0
    for layer in range(65):
        page = _DRAFT_PAGE if layer >= 60 else _MAIN_PAGE
        entries.append(PackedRowEntry("x", f"model.layers.{layer}.attn", page, off))
        off += page
    return tuple(entries), off, off


class _Consumer:
    """A TP1 packed consumer with the controller RPCs and the device faked."""

    def __init__(self, monkeypatch, rows: int = 64, budget: int = 32 * MIB):
        _configure_env(monkeypatch)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: 0)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 1)
        worker = TPURaidenConnectorWorker(
            minimax_m3_vllm_config(
                is_producer=False, tp_size=1, dcp_size=8, packed_staging_rows=rows
            )
        )
        worker.tp_rank = 0
        worker.tp_size = 1
        row_bytes = 4096 * 16
        worker._stage3_row_geometry = {TAG_MM3_PACKED: (row_bytes, row_bytes)}
        worker._raiden_work_unit = "dst-unit-0"
        worker._raiden_controller_address = "10.0.0.2:47700"
        worker._raiden_controller_facade = MagicMock()
        worker._stage3_pull_inflight_bytes = budget
        worker._stage3_packed_row = _pp8_row()
        monkeypatch.setattr(tc, "_pipeline_layer_partition", lambda _c: _PARTITION)
        self.engine = MagicMock()
        self.engine.poll_stats.return_value = ([], [], [])
        worker._raiden_transfer_engine = self.engine
        self.facade = MagicMock()
        worker._stage3_source_facades[SRC] = self.facade
        monkeypatch.setattr(
            worker, "_stage3_source_work_units", lambda _m: ["src-unit-0"]
        )
        monkeypatch.setattr(worker, "_raiden_hbm_memory_type", lambda: "HBM")
        monkeypatch.setattr(worker, "_stage3_tp_group", lambda: None)
        self.packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=MagicMock(pools=["pool0"]),
            rows=StagingRows(rows),
        )
        worker._stage3_packed = self.packed
        monkeypatch.setattr(ps, "synchronize_tensors", lambda pools, wait=True: None)
        self.fence_retired = True
        monkeypatch.setattr(ps, "record_fence_event", lambda: "evt")
        monkeypatch.setattr(ps, "event_is_retired", lambda _e: self.fence_retired)

        self.calls: list[dict[str, Any]] = []

        def _dispatch(pending: _Stage3PendingSubmit, synchronous: bool = False):
            task = worker._stage_stage3_submit_task(pending, synchronous)
            assert task is not None
            self.calls.append(
                {
                    "dst": pending.destination_req_id,
                    "blocks": list(pending.local_blocks),
                    "skip_tokens": task.skip_tokens,
                    **task.call_kwargs,
                }
            )
            worker._stage3_controller_accepted.add(pending.destination_req_id)

        monkeypatch.setattr(worker, "_dispatch_stage3_load_submit", _dispatch)
        self.released: list[tuple[str, list[tuple[str, int]] | None]] = []

        def _release(req_id, meta, synchronous=False, keys=None):
            self.released.append((req_id, keys))

        monkeypatch.setattr(worker, "_stage3_release_producer_registration", _release)
        self.worker = worker

    def step(
        self,
        loads: dict[str, _Stage3LoadMeta] | None = None,
        finished: set[str] | None = None,
        landed: list[str] | None = None,
        failed: list[str] | None = None,
    ) -> tuple[set[str], set[str]]:
        meta: Any = TPUConnectorMetadata()
        for req_id, m in (loads or {}).items():
            meta.reqs_to_load[req_id] = m
        self.worker.process_send_load(meta)
        self.engine.poll_stats.return_value = (
            [],
            list(landed or []),
            list(failed or []),
        )
        results = self.worker.get_transfer_results(finished_req_ids=set(finished or ()))
        self.engine.poll_stats.return_value = ([], [], [])
        assert not any(".c" in r for r in results.finished_recving)
        return set(results.finished_recving), set(results.failed_recving or ())

    @property
    def issued(self) -> list[str]:
        return [call["req_id"] for call in self.calls]

    @property
    def inflight(self) -> set[str]:
        return set(self.worker._stage3_chunk_inflight)

    def assert_clean(self) -> None:
        w = self.worker
        for name in (
            "_stage3_chunked",
            "_stage3_load_chunk_parent",
            "_stage3_chunk_inflight",
            "_stage3_submitted_loads",
            "_stage3_submitted_load_metas",
            "_stage3_source_req_ids",
            "_stage3_destination_req_ids",
            "_load_block_ids",
            "_stage3_pending_submits",
            "_stage3_terminal_loads",
            "_stage3_finished_loads_pending_cleanup",
            "_failed_recving",
            "_reported_recving",
        ):
            assert not getattr(w, name), (name, getattr(w, name))
        assert not self.packed.pending_loads


# --------------------------------------------------------------------------
# Chunk planning
# --------------------------------------------------------------------------


class TestChunkPlan:
    @pytest.mark.parametrize(("num_tokens", "chunks"), [(150_000, 37), (700_000, 171)])
    def test_agentx_sizes_at_32_mib_pp7_chunks(self, num_tokens, chunks):
        # 4096 tokens x 7568 B/token (PP7) = 31.0 MB <= 32 MiB per chunk.
        chunk_tokens = 32 * MIB // _PP7_BYTES_PER_TOKEN // BLOCK * BLOCK
        assert chunk_tokens == 4096
        pulled, skipped = chunk_plan.plan_chunks(
            req_id="r",
            uuid=7,
            num_tokens=num_tokens,
            chunk_tokens=chunk_tokens,
            skip_tokens=0,
            block_tokens=BLOCK,
        )
        assert (len(pulled), skipped) == (chunks, [])
        assert pulled[-1].block1 == math.ceil(num_tokens / BLOCK)
        assert sum(c.num_tokens for c in pulled) == num_tokens

    def test_ids_ranges_and_blocks_tile_the_request(self):
        pulled, _ = chunk_plan.plan_chunks(
            req_id="cmpl-1",
            uuid=(1 << 63) - 2,
            num_tokens=5000,
            chunk_tokens=2048,
            skip_tokens=0,
            block_tokens=BLOCK,
        )
        assert [(c.req_id, c.uuid) for c in pulled] == [
            ("cmpl-1.c0", (1 << 63) - 2),
            ("cmpl-1.c1", (1 << 63) - 1),
            ("cmpl-1.c2", 0),
        ]
        assert [(c.tok0, c.tok1) for c in pulled] == [
            (0, 2048),
            (2048, 4096),
            (4096, 5000),
        ]
        assert [(c.block0, c.block1) for c in pulled] == [(0, 2), (2, 4), (4, 5)]

    @pytest.mark.parametrize(
        ("skip", "skipped", "first"),
        [
            (2048, [0], (1, 0, 0, 2)),
            (3072, [0], (1, 1024, 0, 1)),
            (4096, [0, 1], (2, 0, 0, 1)),
        ],
    )
    def test_prefix_skip(self, skip, skipped, first):
        pulled, dropped = chunk_plan.plan_chunks(
            req_id="r",
            uuid=1,
            num_tokens=5000,
            chunk_tokens=2048,
            skip_tokens=skip,
            block_tokens=BLOCK,
        )
        assert [c.index for c in dropped] == skipped
        c = pulled[0]
        assert (c.index, c.skip_tokens, c.block0, c.block1) == first
        # The pulled chunks cover exactly the suffix's destination blocks.
        assert pulled[-1].block1 == math.ceil(5000 / BLOCK) - skip // BLOCK
        for a, b in zip(pulled, pulled[1:]):
            assert a.block1 == b.block0 and b.skip_tokens == 0

    @pytest.mark.parametrize(
        ("params", "ok"),
        [
            ({}, True),
            ({"stage3_chunk_tokens": 2048, "stage3_chunk_count": 3}, True),
            ({"stage3_chunk_tokens": 2048}, False),
            ({"stage3_chunk_tokens": 1000, "stage3_chunk_count": 5}, False),
            ({"stage3_chunk_tokens": 2048, "stage3_chunk_count": 4}, False),
            ({"stage3_chunk_tokens": 8192, "stage3_chunk_count": 1}, False),
            ({"stage3_chunk_tokens": "2048", "stage3_chunk_count": 3}, False),
        ],
    )
    def test_param_validation(self, params, ok):
        reason = chunk_plan.validate_chunk_params(
            params, num_tokens=5000, block_tokens=BLOCK
        )
        assert (reason is None) == ok, reason


# --------------------------------------------------------------------------
# Span equivalence: chunk k registered as a standalone request, rebased to
# the chunk's place, is the whole-request lowering.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("num_tokens", [5000, 6144, 1025 + 2048])
def test_chunk_spans_concatenate_to_whole_request_spans(num_tokens):
    page, dcp, row = 128, 8, 4096
    kw = dict(
        tag="mm3.packed",
        page_tokens=page,
        dst_dcp_size=dcp,
        dst_row_bytes=row,
        segments=[PackedRowSegment(0, 0, 1000), PackedRowSegment(1000, 2000, 500)],
        draft_pages=[PackedRowSegment(1500, 3000, 1024)],
        draft_heads=4,
        draft_head_ranks=2,
    )
    rows = list(range(500, 500 + math.ceil(num_tokens / page)))
    whole = lower_packed_pipeline_spans(num_tokens=num_tokens, block_ids=rows, **kw)
    chunk_tokens = 2048
    pulled, _ = chunk_plan.plan_chunks(
        req_id="r",
        uuid=1,
        num_tokens=num_tokens,
        chunk_tokens=chunk_tokens,
        skip_tokens=0,
        block_tokens=page * dcp,
    )
    spans, block_ids, declared = [], [], 0
    for c in pulled:
        p0 = c.tok0 // page
        part = lower_packed_pipeline_spans(
            num_tokens=c.num_tokens,
            block_ids=rows[p0 : p0 + math.ceil(c.num_tokens / page)],
            **kw,
        )
        assert part.dst_space_version == 1
        block_ids += part.block_ids
        declared += part.declared_bytes
        for s in part.spans:
            spans.append(
                dataclasses.replace(
                    s,
                    src_block_ordinal=s.src_block_ordinal + p0,
                    dst_offset_bytes=s.dst_offset_bytes + c.block0 * row,
                )
            )
    assert tuple(block_ids) == whole.block_ids
    assert tuple(spans) == whole.spans
    assert declared == whole.declared_bytes


# --------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------


class TestUnchunkedPathUnchanged:
    def test_n1_issues_todays_single_transfer(self, monkeypatch):
        c = _Consumer(monkeypatch)
        done, _ = c.step(loads={"reqA": _meta("srcA", 201, 5000)})
        assert done == set()
        assert c.calls == [
            {
                "dst": "reqA",
                "blocks": [100, 101, 102, 103, 104],
                "skip_tokens": 0,
                "src_units": ["src-unit-0"],
                "dst_units": ["dst-unit-0"],
                "req_id": "srcA",
                "dst_device_block_ids": [0, 1, 2, 3, 4],
                "dst_mem_type": "HBM",
                "use_block_chunks": True,
                "src_controller_address": SRC,
                "dst_controller_address": "10.0.0.2:47700",
                "uuid": 201,
                "is_sender": True,
                "num_tokens": 5000,
                "transfer_pool_tags": [TAG_MM3_PACKED],
                "dst_block_counts": [5],
            }
        ]
        assert not c.worker._stage3_chunked and not c.inflight
        done, _ = c.step(landed=["srcA"])
        assert done == {"reqA"}
        assert c.released == []

    def test_unchunked_loads_bypass_the_chunk_budget(self, monkeypatch):
        c = _Consumer(monkeypatch, budget=0)
        c.step(
            loads={f"r{i}": _meta(f"s{i}", 10 + i, 4096, 100 + 8 * i) for i in range(6)}
        )
        assert c.issued == [f"s{i}" for i in range(6)]

    def test_release_of_unchunked_meta_cancels_the_base_key(self, monkeypatch):
        c = _Consumer(monkeypatch)
        w = c.worker
        facade = MagicMock()
        facade.cancel_request_blocks_if_unclaimed.return_value = True
        w._stage3_source_facades[SRC] = facade
        TPURaidenConnectorWorker._stage3_release_producer_registration(
            w, "reqA", _meta("srcA", 201, 5000), synchronous=True
        )
        assert [
            call.kwargs
            for call in facade.cancel_request_blocks_if_unclaimed.call_args_list
        ] == [{"req_id": "srcA", "uuid": 201}]


class TestChunkedPull:
    def test_pp7_chunk_cost(self, monkeypatch):
        c = _Consumer(monkeypatch)
        assert c.worker._stage3_chunk_cost(1) == _PP7_BYTES_PER_TOKEN * BLOCK
        assert (
            c.worker._stage3_chunk_cost(4) <= 32 * MIB < c.worker._stage3_chunk_cost(5)
        )

    def test_each_chunk_is_its_own_transfer_into_its_own_blocks(self, monkeypatch):
        c = _Consumer(monkeypatch, budget=1 << 40)
        c.step(loads={"reqA": _meta("srcA", 201, 5000, chunk_tokens=2048)})
        assert [
            (x["dst"], x["req_id"], x["uuid"], x["num_tokens"], x["blocks"])
            for x in c.calls
        ] == [
            ("reqA.c0", "srcA.c0", 201, 2048, [100, 101]),
            ("reqA.c1", "srcA.c1", 202, 2048, [102, 103]),
            ("reqA.c2", "srcA.c2", 203, 904, [104]),
        ]
        for x in c.calls:
            assert x["use_block_chunks"] is True
            assert x["transfer_pool_tags"] == [TAG_MM3_PACKED]
            assert x["dst_block_counts"] == [len(x["blocks"])]
            assert "dst_skip_bytes" not in x

    def test_completion_only_after_every_chunk(self, monkeypatch):
        c = _Consumer(monkeypatch, budget=1 << 40)
        c.step(loads={"reqA": _meta("srcA", 201, 5000, chunk_tokens=2048)})
        assert c.step(landed=["srcA.c2"]) == (set(), set())
        assert c.step(landed=["srcA.c0", "srcA.c0"]) == (set(), set())
        # A duplicate terminal of a finished chunk is ignored.
        assert c.step(landed=["srcA.c0"]) == (set(), set())
        assert c.step(landed=["srcA.c1"]) == ({"reqA"}, set())
        assert c.step() == (set(), set())
        # Every chunk was unpacked into its own blocks, in order of landing.
        unpacked = [
            list(call.args[1]) for call in c.packed.staging.unpack.call_args_list
        ]
        assert unpacked == [[104], [100, 101], [102, 103]]
        c.step(finished={"reqA"})
        c.assert_clean()
        assert c.packed.rows.num_free == c.packed.num_rows

    def test_inflight_budget_32_mib(self, monkeypatch):
        # 2048-token chunks are 15.5 MB on PP7: two fit 32 MiB.
        c = _Consumer(monkeypatch)
        c.step(loads={"reqA": _meta("srcA", 1, 7 * 2048, chunk_tokens=2048)})
        assert c.issued == ["srcA.c0", "srcA.c1"]
        c.step()
        assert c.issued == ["srcA.c0", "srcA.c1"]
        c.step(landed=["srcA.c0"])
        assert c.issued == ["srcA.c0", "srcA.c1", "srcA.c2"]
        assert c.inflight == {"reqA.c1", "reqA.c2"}
        c.step(landed=["srcA.c1", "srcA.c2"])
        assert c.issued[-2:] == ["srcA.c3", "srcA.c4"]
        for k in range(3, 7):
            c.step(landed=[f"srcA.c{k}"])
            assert len(c.inflight) <= 2
        assert c.issued == [f"srcA.c{k}" for k in range(7)]

    def test_one_chunk_always_moves_and_at_most_four(self, monkeypatch):
        # 4096-token chunks (31.0 MB) under a budget below one chunk: one.
        c = _Consumer(monkeypatch, budget=16 * MIB)
        c.step(loads={"reqA": _meta("srcA", 1, 4 * 4096, chunk_tokens=4096)})
        assert c.issued == ["srcA.c0"]
        c.step(landed=["srcA.c0"])
        assert c.issued == ["srcA.c0", "srcA.c1"]
        # Budget far above: the producer's 4 staging leases cap it.
        c = _Consumer(monkeypatch, budget=1 << 40)
        c.step(loads={"reqA": _meta("srcA", 1, 9 * 1024, chunk_tokens=1024)})
        assert c.issued == [f"srcA.c{k}" for k in range(4)]

    @pytest.mark.parametrize(("mib", "depth"), [(32, 1), (64, 2)])
    def test_4096_token_chunks(self, monkeypatch, mib, depth):
        c = _Consumer(monkeypatch, budget=mib * MIB)
        c.step(loads={"reqA": _meta("srcA", 1, 5 * 4096, chunk_tokens=4096)})
        assert c.issued == [f"srcA.c{k}" for k in range(depth)]

    def test_pipelined_in_order_oldest_request_first(self, monkeypatch):
        c = _Consumer(monkeypatch)
        c.step(
            loads={
                "reqA": _meta("srcA", 1, 3 * 2048, 100, chunk_tokens=2048),
                "reqB": _meta("srcB", 50, 3 * 2048, 200, chunk_tokens=2048),
                "reqC": _meta("srcC", 90, 2048, 300),
            }
        )
        # Chunk 1's RPC is issued while chunk 0 is in flight; the unchunked
        # reqC is not held behind the chunk budget.
        assert c.issued == ["srcA.c0", "srcA.c1", "srcC"]
        order = list(c.issued)
        landed = ["srcA.c0", "srcA.c1", "srcA.c2", "srcB.c0", "srcB.c1"]
        for name in landed:
            c.step(landed=[name])
        done, _ = c.step(landed=["srcB.c2", "srcC"])
        assert done == {"reqB", "reqC"}
        chunk_order = [r for r in c.issued if ".c" in r]
        assert chunk_order == [f"{s}.c{k}" for s in ("srcA", "srcB") for k in range(3)]
        assert c.issued[: len(order)] == order

    def test_abort_mid_pull(self, monkeypatch):
        c = _Consumer(monkeypatch)
        c.step(loads={"reqA": _meta("srcA", 201, 6 * 2048, chunk_tokens=2048)})
        c.step(landed=["srcA.c0"])
        assert c.inflight == {"reqA.c1", "reqA.c2"}
        # Aborted with c1/c2 in flight and c3..c5 queued: the queued chunks
        # are cancelled, nothing more is issued, and the request reports only
        # after the in-flight chunks reach a terminal.
        done, _ = c.step(finished={"reqA"})
        assert done == set()
        assert [r for r, _ in c.released] == ["reqA.c3", "reqA.c4", "reqA.c5"]
        assert c.issued == ["srcA.c0", "srcA.c1", "srcA.c2"]
        assert c.step(landed=["srcA.c1"]) == (set(), set())
        done, failed = c.step(failed=["srcA.c2"])
        assert done == {"reqA"}
        assert c.issued == ["srcA.c0", "srcA.c1", "srcA.c2"]
        c.assert_clean()
        # The aborted chunks' landed bytes were never unpacked.
        assert len(c.packed.staging.unpack.call_args_list) == 1

    def test_chunk_failure_fails_the_whole_request(self, monkeypatch):
        c = _Consumer(monkeypatch)
        meta = _meta("srcA", 201, 5 * 2048, chunk_tokens=2048)
        c.step(loads={"reqA": meta})
        done, failed = c.step(failed=["srcA.c0"])
        # c1 is still in flight: no report yet, and c2..c4 are cancelled.
        assert (done, failed) == (set(), set())
        assert c.issued == ["srcA.c0", "srcA.c1"]
        assert sorted(r for r, _ in c.released) == [
            "reqA.c0",
            "reqA.c2",
            "reqA.c3",
            "reqA.c4",
        ]
        c.worker._failed_block_ids.clear()
        done, failed = c.step(landed=["srcA.c1"])
        assert done == failed == {"reqA"}
        assert c.worker.get_block_ids_with_load_errors() == set()
        c.step(finished={"reqA"})
        c.assert_clean()

    def test_whole_request_blocks_reported_on_failure(self, monkeypatch):
        c = _Consumer(monkeypatch)
        meta = _meta("srcA", 201, 3 * 2048, chunk_tokens=2048)
        c.step(loads={"reqA": meta})
        c.step(landed=["srcA.c0"])
        c.worker.process_send_load(TPUConnectorMetadata())
        c.engine.poll_stats.return_value = ([], [], ["srcA.c1", "srcA.c2"])
        _, done = c.worker.get_finished(set())
        c.engine.poll_stats.return_value = ([], [], [])
        assert done == {"reqA"}
        assert c.worker._pending_failed_block_ids == set(meta.local_block_ids)

    def test_prefix_skip_cancels_covered_chunks(self, monkeypatch):
        c = _Consumer(monkeypatch, budget=1 << 40)
        meta = _meta("srcA", 201, 5000, chunk_tokens=2048, skip_tokens=3072)
        c.step(loads={"reqA": meta})
        assert c.released == [("reqA", [("srcA.c0", 201)])]
        assert [(x["req_id"], x["blocks"], x["skip_tokens"]) for x in c.calls] == [
            ("srcA.c1", [100], 1024),
            ("srcA.c2", [101], 0),
        ]
        assert "dst_skip_bytes" in c.calls[0]
        done, _ = c.step(landed=["srcA.c1", "srcA.c2"])
        assert done == {"reqA"}

    def test_chunk_path_unavailable_fails_loudly(self, monkeypatch):
        c = _Consumer(monkeypatch)
        c.worker._stage3_packed = None
        done, failed = c.step(
            loads={"reqA": _meta("srcA", 201, 5000, chunk_tokens=2048)}
        )
        assert done == failed == {"reqA"}
        assert c.calls == []
        # Every chunk registration is cancelled; the base key is never pulled.
        assert c.released == [("reqA", None)]

    def test_release_of_chunked_meta_cancels_every_chunk(self, monkeypatch):
        c = _Consumer(monkeypatch)
        w = c.worker
        facade = MagicMock()
        w._stage3_source_facades[SRC] = facade
        meta = dataclasses.replace(
            _meta("srcA", 201, 5000, chunk_tokens=2048), release_only=True
        )
        TPURaidenConnectorWorker._stage3_release_producer_registration(
            w, "reqA", meta, synchronous=True
        )
        assert [
            call.kwargs
            for call in facade.cancel_request_blocks_if_unclaimed.call_args_list
        ] == [{"req_id": f"srcA.c{k}", "uuid": 201 + k} for k in range(3)]


def test_tp_ranks_pace_chunks_in_lockstep(monkeypatch):
    """Rank 0 alone admits chunks; every rank dispatches the same chunks in
    the same order with the same collectives."""
    import torch

    _configure_env(monkeypatch)
    cfg = minimax_m3_vllm_config(
        is_producer=False, tp_size=2, dcp_size=8, packed_staging_rows=16
    )
    calls: dict[int, list[str]] = {0: [], 1: []}
    payload: dict[str, Any] = {}

    def _make(rank: int, rows_obj: Any) -> TPURaidenConnectorWorker:
        monkeypatch.setattr(tc, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(tc, "get_tensor_model_parallel_world_size", lambda: 2)
        w = TPURaidenConnectorWorker(cfg)
        w.tp_rank, w.tp_size = rank, 2
        w._raiden_controller_address = "10.0.0.2:47700"
        w._raiden_controller_facade = MagicMock()
        w._stage3_pull_inflight_bytes = 32 * MIB
        w._stage3_chunk_block_bytes = _PP7_BYTES_PER_TOKEN * BLOCK
        w._stage3_packed = PackedStage3StagingController(
            tag=TAG_MM3_PACKED, staging=MagicMock(pools=["pool0"]), rows=rows_obj
        )

        def _bcast(obj, src=0):
            calls[rank].append("broadcast")
            if rank == 0:
                payload["d"] = obj
            return payload["d"]

        group = MagicMock(world_size=2, cpu_group=f"cpu{rank}")
        group.broadcast_object = _bcast
        monkeypatch.setattr(w, "_stage3_tp_group", lambda: group)
        monkeypatch.setattr(w, "_stage3_sharded_consumer", lambda: True)
        monkeypatch.setattr(
            w,
            "_dispatch_one_stage3_load",
            lambda **kw: calls[rank].append(f"dispatch:{kw['destination_req_id']}"),
        )
        monkeypatch.setattr(
            w, "_stage3_release_producer_registration", lambda *a, **k: None
        )
        w.group = group
        return w

    def _all_gather(out, obj, group=None):
        calls[0 if group == "cpu0" else 1].append("all_gather")
        for i in range(len(out)):
            out[i] = dict(obj)

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather)
    forbidden = MagicMock(num_rows=16)
    forbidden.take.side_effect = AssertionError("rank 1 called take()")
    forbidden.give.side_effect = AssertionError("rank 1 called give()")
    ranks = [_make(0, StagingRows(16)), _make(1, forbidden)]
    for w in ranks:
        w._submit_stage3_chunked_load(
            "reqA",
            _meta("srcA", 201, 4 * 2048, chunk_tokens=2048),
            tp_group=w.group,
            synchronous=False,
            dst_controller_address="10.0.0.2:47700",
        )
    for w in ranks:
        w._drain_stage3_packed_pending_loads()
    assert calls[0] == calls[1] == ["broadcast", "dispatch:reqA.c0", "dispatch:reqA.c1"]
    # Only rank 0 sees chunk 0's terminal this step: rank 0's decision rules.
    ranks[0]._stage3_terminal_loads.add("reqA.c0")
    for w in ranks:
        w._settle_stage3_chunked_loads()
        w._drain_stage3_packed_pending_loads()
    assert calls[0] == calls[1]
    assert calls[0][-1] == "dispatch:reqA.c2"
    assert ranks[0]._stage3_packed.recv_rows == ranks[1]._stage3_packed.recv_rows


@pytest.mark.parametrize(
    ("budget", "rows", "chunk", "ok"),
    [
        (32 * MIB, 64, {}, True),
        (32 * MIB, 64, {"stage3_chunk_tokens": 2048, "stage3_chunk_count": 3}, True),
        (32 * MIB, 64, {"stage3_chunk_tokens": 2048, "stage3_chunk_count": 2}, False),
        (0, 64, {"stage3_chunk_tokens": 2048, "stage3_chunk_count": 3}, False),
        (32 * MIB, 0, {"stage3_chunk_tokens": 2048, "stage3_chunk_count": 3}, False),
        (0, 0, {}, True),
    ],
)
def test_admission(monkeypatch, budget, rows, chunk, ok):
    """Chunk params are admitted only well formed and on an engine that
    takes chunked pulls; anything else is refused, never pulled as the base
    key."""
    from types import SimpleNamespace

    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        TPURaidenConnectorScheduler,
    )

    _configure_env(monkeypatch)
    monkeypatch.setattr(tc, "_stage3_pull_inflight_bytes", lambda _c: budget)
    sched = TPURaidenConnectorScheduler(
        minimax_m3_vllm_config(is_producer=False, dcp_size=8, packed_staging_rows=rows)
    )
    req = SimpleNamespace(request_id="dst-1", num_prompt_tokens=6000)
    params = {
        "req_id": "src-1",
        "uuid": 12345,
        "num_tokens": 5000,
        "src_controller_address": SRC,
        "src_job_name": "prefill",
        "src_engine_id": "prefill-engine",
        "src_data_replica_idx": 0,
        "src_parallelism": 8,
        "dst_tp_size": 8,
        "dst_dcp_size": 8,
        "dst_interleave_size": 128,
        **chunk,
    }
    reason = sched._validate_load_params(req, params)
    assert (reason is None) == ok, reason
    if ok:
        assert tc._stage3_chunk_tokens(params) == chunk.get("stage3_chunk_tokens", 0)


@pytest.mark.skipif(
    importlib.util.find_spec("vllm_torchtpu.models.minimax_m3.experimental") is None,
    reason="needs the MiniMax M3 model plan (experimental/)",
)
@pytest.mark.parametrize(
    ("profile", "mib"),
    [
        ("agentx-disagg-decode-r1-wide-c-dt3-r5", 0),
        ("agentx-disagg-decode-r1-wide-c-dt3-r5-cpull", 32),
        ("agentx-disagg-decode-r1-wide-c-dt3-r5-cpull64", 64),
        ("agentx-disagg-decode-r1-wide-c-dt3-r5-cpull128", 128),
    ],
)
def test_inflight_knob_from_the_model_plan_profile(monkeypatch, profile, mib):
    from types import SimpleNamespace

    from tests.models.minimax_m3.experimental.test_plan import _config
    from vllm_torchtpu.models.minimax_m3.experimental import pp
    from vllm_torchtpu.platforms import pp_validation

    cfg = _config(tp=8, dcp=8, additional={"model_plan": {"profile": profile}})
    assert pp.stage3_pull_inflight_mib(cfg) == mib
    monkeypatch.setitem(
        pp_validation._STAGE3_PULL_INFLIGHT,
        "Fake",
        "vllm_torchtpu.models.minimax_m3.experimental.pp:stage3_pull_inflight_mib",
    )
    cfg.model_config = SimpleNamespace(architectures=["Fake"])
    assert pp_validation.stage3_pull_inflight_bytes(cfg) == mib * MIB
    cfg.model_config = SimpleNamespace(architectures=["Nope"])
    assert pp_validation.stage3_pull_inflight_bytes(cfg) == 0


@pytest.mark.parametrize(("env", "mib"), [(None, 0), ("0", 0), ("64", 64)])
def test_inflight_from_env_without_a_registered_value(monkeypatch, env, mib):
    """A model that registers no in-flight value takes chunked pulls only
    under TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB (default 0: refused)."""
    from types import SimpleNamespace

    from vllm_torchtpu.platforms import pp_validation

    if env is None:
        monkeypatch.delenv("TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB", raising=False)
    else:
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_PULL_INFLIGHT_MIB", env)
    cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=["Nope"]))
    assert pp_validation.stage3_pull_inflight_bytes(cfg) == 0
    assert tc._stage3_pull_inflight_bytes(cfg) == mib * MIB
    # A registered (model plan) value wins over the variable.
    monkeypatch.setitem(
        pp_validation._STAGE3_PULL_INFLIGHT, "Fake", f"{__name__}:_thirty_two"
    )
    cfg.model_config = SimpleNamespace(architectures=["Fake"])
    assert tc._stage3_pull_inflight_bytes(cfg) == 32 * MIB


def _thirty_two(_cfg) -> int:
    return 32
