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
"""Single-host HBM transfer check for DSv4 per-tag ``dst_skip_bytes``.

Hosts a virtual producer and consumer on one TPU and drives
``coordinate_transfer`` with the wire arguments returned by
``TPURaidenConnectorWorker._stage3_load_wire_args``. Adopted prefix blocks are
pre-filled with sentinel bytes before the transfer and verified untouched
afterward, while suffix blocks and non-prefix-cacheable state blocks are
verified byte-for-byte against the producer.
"""

import functools
import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

from vllm_torchtpu import envs as tpu_envs
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import LoadMeta
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.byte_spans import (
    lower_dsv4_row_spans,
)
from vllm_torchtpu.layers.adapter.custom_ops.deepseek_v4 import (
    deepseek_v4_compressor,
)

from .raiden_test_utils import (
    dsv4_mla_spec,
    dsv4_swa_spec,
    make_raiden_worker,
    uniform_type_group,
)
from .test_pcp_tp_dcp_transfer_tpu import _store
from .test_raiden_fa_layout_calibration_tpu import _require_e0_runtime
from .tpu_test_utils import run_in_isolated_process

pytestmark = pytest.mark.tpu_test

_NUM_BLOCKS = 32
_NOPE_ROWS = 256  # 256 * 512 = 131072 bytes per block
_ROPE_ROWS = 64  # 64 * 512 = 32768 bytes per block
_ROW_BYTES = 512
_KEPT_SENTINEL = 0xA5
_DST_SENTINEL = 0x5A


def _block_pattern(tag_seed: int, block_id: int, num_rows: int) -> bytes:
    """Deterministic bytes unique to every (tag, block, row) triple."""
    rows = np.arange(num_rows, dtype=np.uint32)[:, None]
    cols = np.arange(_ROW_BYTES // 4, dtype=np.uint32)[None, :]
    words = (
        np.uint32(tag_seed * 0x1000000 + block_id * 0x10000)
        ^ (rows * np.uint32(0x9E3779B1))
        ^ (cols * np.uint32(0x85EBCA6B))
    )
    return words.tobytes()


def _build_dsv4_tpu_manifest(torch, sync):
    nope = torch.zeros((_NUM_BLOCKS, _NOPE_ROWS, 128), dtype=torch.int32, device="tpu")
    rope = torch.zeros((_NUM_BLOCKS, _ROPE_ROWS, 128), dtype=torch.int32, device="tpu")
    sync.synchronize([nope, rope], wait=True)

    attn = "model.layers.0.self_attn.attn"
    swa = "model.layers.0.self_attn.swa_cache"
    state = f"{attn}.compressor.state_cache"
    named = {attn: (nope, rope), swa: nope, state: (nope, rope)}
    groups = [
        uniform_type_group(
            [attn], dsv4_mla_spec(block_size=1024, head_size=1024, tokens_per_state=4)
        ),
        uniform_type_group([swa], dsv4_swa_spec(block_size=128, sliding_window=256)),
        uniform_type_group(
            [state],
            deepseek_v4_compressor.RunLocalStateSpec(
                block_size=256,
                num_kv_heads=1,
                head_size=1024,
                dtype=torch.uint8,
                sliding_window=256,
                alignment=None,
            ),
        ),
    ]
    manifest = rpm.build_dsv4_pool_manifest(
        named_kv_caches=named, kv_cache_groups=groups, raw_tensors=()
    )
    return manifest, groups, [nope, rope]


def _run_dsv4_prefix_skip(num_tokens: int, skip_tokens: int) -> None:
    os.environ["RAIDEN_DISABLE_SINGLETON_WORKER"] = "1"
    os.environ["TPU_USE_RAIDEN_KV_CACHE_MANAGER"] = "1"
    os.environ["TPU_RAIDEN_DSV4_ADMISSION"] = "1"
    os.environ["TPU_RAIDEN_TRANSFER_PARALLELISM"] = "1"
    for key in (
        "TPU_USE_RAIDEN_KV_CACHE_MANAGER",
        "TPU_RAIDEN_DSV4_ADMISSION",
        "TPU_RAIDEN_TRANSFER_PARALLELISM",
    ):
        vars(tpu_envs).pop(key, None)

    torch, sync, _, _ = _require_e0_runtime()
    from tpu_sync.api.torch import reshard_client
    from tpu_sync.api.torch.kv_cache_manager import KVCacheManager

    if not getattr(reshard_client, "SUPPORTS_DST_SKIP_BYTES", False):
        pytest.skip("installed tpu-sync reshard client lacks SUPPORTS_DST_SKIP_BYTES")

    stores = [_store("dsv4-producer"), _store("dsv4-consumer")]
    manifests, managers, units, keep_alive = [], [], [], []
    groups = None
    for role, (store, client, _) in enumerate(stores):
        manifest, groups, tensors = _build_dsv4_tpu_manifest(torch, sync)
        manifests.append(manifest)
        keep_alive.extend(tensors)
        manager = KVCacheManager(
            kv_caches=list(manifest.storages),
            local_control_port=0,
            max_blocks=_NUM_BLOCKS,
            num_slots=1,
            node_id=0,
            listener_port=0,
            parallelism=1,
            raiden_worker_port=0,
            raiden_controller_address=store.raiden_controller_address,
            worker_id="worker_0",
        )
        manager.register_pools(manifest.pool_dicts())
        unit = SimpleNamespace(
            job_name="pd-tpu-ut",
            job_replica_id=f"dsv4-role{role}",
            data_name="kv.dsv4",
            data_replica_idx=0,
        )
        client.register_work_unit(
            unit,
            shards=[manager.transfer_address],
            control_plane_rpc_address=manager.listener_address,
            pool_manifest=manifest.pools,
            layout_fingerprint="dsv4-skip-ut",
            page_tokens=1024,
            transfer_parallelism=1,
            transfer_rank=0,
        )
        managers.append(manager)
        units.append(unit)

    assert groups is not None
    worker = make_raiden_worker(
        tp_rank=0, tp_size=1, is_producer=False, dp_size=1, block_size=1024
    )
    plan = worker._measure_dsv4_pool_plan(manifests[1], groups)
    worker._stage3_dsv4_plan = plan

    # Assign disjoint block IDs per group (swa and state alias the nope buffer).
    def _tables(base_offset: int) -> list[list[int]]:
        next_id = base_offset
        tables: list[list[int]] = []
        for group in worker._stage3_dsv4_transfer_groups:
            total = (num_tokens + group.page_tokens - 1) // group.page_tokens
            dropped = (
                0
                if group.window_tokens is None
                else max(0, num_tokens - group.window_tokens + 1) // group.page_tokens
            )
            live = list(range(next_id, next_id + total - dropped))
            next_id += len(live)
            tables.append([0] * dropped + live)
        return tables

    src_tables = _tables(base_offset=1)
    dst_tables = _tables(base_offset=10)
    src_live = worker._stage3_dsv4_group_blocks(
        SimpleNamespace(group_block_ids=src_tables), num_tokens
    )
    dst_live = worker._stage3_dsv4_group_blocks(
        SimpleNamespace(group_block_ids=dst_tables), num_tokens
    )

    # Populate producer live blocks and register per-tag byte spans.
    src_bytes: dict[tuple[str, int], bytes] = {}
    storage_by_tag = {p.tag: p.storage_index for p in manifests[0].pools}
    src_touched: dict[int, list[int]] = {0: [], 1: []}
    spans = []
    for seed, pool in enumerate(plan, start=1):
        live = src_live[pool.plan_position]
        sidx = storage_by_tag[pool.tag]
        num_rows = pool.live_bytes_per_block // _ROW_BYTES
        for bid in live.pages:
            data = _block_pattern(seed, bid, num_rows)
            src_bytes[(pool.tag, bid)] = data
            managers[0].write_block_bytes(sidx, bid, data)
            src_touched[sidx].append(bid)
        spans.append(
            lower_dsv4_row_spans(
                tag=pool.tag,
                num_tokens=live.num_tokens,
                transfer_rank=0,
                parallelism=1,
                page_tokens=pool.page_tokens,
                live_bytes_per_block=pool.live_bytes_per_block,
                row_bytes=pool.row_bytes,
                block_ids=live.pages,
            )
        )
    for sidx, bids in src_touched.items():
        if bids:
            managers[0].h2d_pool_blocks(sidx, sorted(set(bids))).wait()

    req_id = f"dsv4-skip-{num_tokens}-{skip_tokens}"
    uuid = 500 + num_tokens
    stores[0][1].register_request_blocks(
        req_id, uuid, units[0], src_live[0].pages, spans
    )

    meta = LoadMeta(
        uuid=uuid,
        source_req_id=req_id,
        local_block_ids=dst_tables[0][skip_tokens // 1024 :],
        num_tokens=num_tokens,
        src_controller_address=stores[0][2],
        src_job_name="pd-tpu-ut",
        src_engine_id="dsv4-role0",
        src_data_replica_idx=0,
        src_parallelism=1,
        group_block_ids=dst_tables,
        skip_tokens=skip_tokens,
    )
    tags, dst_blocks, dst_counts, clip_kwargs, got_skip, _ = (
        worker._stage3_load_wire_args(meta, meta.local_block_ids, num_tokens)
    )
    assert got_skip == skip_tokens
    expected_swa_skip = 2 * _NOPE_ROWS * _ROW_BYTES if num_tokens == 1100 else 0
    assert clip_kwargs == {
        "dst_skip_bytes": [
            _NOPE_ROWS * _ROW_BYTES,
            _ROPE_ROWS * _ROW_BYTES,
            expected_swa_skip,
            0,
        ]
    }

    # Pre-fill consumer blocks: 0xA5 on adopted prefix pages, 0x5A on targets.
    kept_blocks: dict[tuple[str, int], int] = {}
    dst_touched: dict[int, list[int]] = {0: [], 1: []}
    cursor = 0
    for pool, count in zip(plan, dst_counts):
        live_pages = dst_live[pool.plan_position].pages
        target_pages = dst_blocks[cursor : cursor + count]
        cursor += count
        kept = live_pages[: len(live_pages) - len(target_pages)]
        assert live_pages[len(kept) :] == target_pages
        sidx = storage_by_tag[pool.tag]
        for bid in kept:
            managers[1].write_block_bytes(
                sidx, bid, bytes([_KEPT_SENTINEL]) * pool.live_bytes_per_block
            )
            kept_blocks[(pool.tag, bid)] = pool.live_bytes_per_block
            dst_touched[sidx].append(bid)
        for bid in target_pages:
            managers[1].write_block_bytes(
                sidx, bid, bytes([_DST_SENTINEL]) * pool.live_bytes_per_block
            )
            dst_touched[sidx].append(bid)
    for sidx, bids in dst_touched.items():
        if bids:
            managers[1].h2d_pool_blocks(sidx, sorted(set(bids))).wait()

    assert stores[0][1].coordinate_transfer(
        src_units=[units[0]],
        dst_units=[units[1]],
        req_id=req_id,
        uuid=uuid,
        use_block_chunks=True,
        is_sender=True,
        dst_mem_type=2,
        src_controller_address=stores[0][2],
        dst_controller_address=stores[1][2],
        dst_device_block_ids=dst_blocks,
        dst_block_counts=dst_counts,
        transfer_pool_tags=tags,
        **clip_kwargs,
    )

    sent, received = False, False
    deadline = time.monotonic() + 30
    while not (sent and received) and time.monotonic() < deadline:
        done_send, _, failed_src = managers[0].poll_stats()
        _, done_recv, failed_dst = managers[1].poll_stats()
        assert not failed_src and not failed_dst, (failed_src, failed_dst)
        sent = sent or req_id in done_send
        received = received or req_id in done_recv
        time.sleep(0.01)
    assert sent and received, (sent, received)

    for sidx, bids in dst_touched.items():
        if bids:
            managers[1].d2h_pool_blocks(sidx, sorted(set(bids))).wait()

    # Every kept prefix block must stay untouched (all 0xA5).
    for (tag, bid), nbytes in kept_blocks.items():
        got = managers[1].read_block_bytes(storage_by_tag[tag], bid)
        assert got[:nbytes] == bytes([_KEPT_SENTINEL]) * nbytes, (tag, bid)

    # Every transferred suffix / non-cacheable block must match producer bytes.
    cursor = 0
    for pool, span, count in zip(plan, spans, dst_counts):
        s_pages = src_live[pool.plan_position].pages
        target_pages = dst_blocks[cursor : cursor + count]
        cursor += count
        kept_count = len(s_pages) - len(target_pages)
        src_suffix = s_pages[kept_count:]
        skip_b = kept_count * pool.live_bytes_per_block
        remaining = span.declared_bytes - skip_b
        assert remaining > 0
        sidx = storage_by_tag[pool.tag]
        for s_bid, d_bid in zip(src_suffix, target_pages):
            check_len = min(pool.live_bytes_per_block, remaining)
            got = managers[1].read_block_bytes(sidx, d_bid)[:check_len]
            want = src_bytes[(pool.tag, s_bid)][:check_len]
            assert got == want, (pool.tag, s_bid, d_bid, check_len)
            remaining -= check_len
        assert remaining == 0


@pytest.mark.parametrize(
    ("num_tokens", "skip_tokens"),
    [(1100, 1024), (2047, 1024)],
    ids=["hit_inside_window", "hit_behind_window"],
)
def test_dsv4_per_tag_dst_skip_bytes_preserves_adopted_prefix_blocks(
    num_tokens: int, skip_tokens: int
):
    run_in_isolated_process(
        functools.partial(_run_dsv4_prefix_skip, num_tokens, skip_tokens),
        timeout=180,
    )
