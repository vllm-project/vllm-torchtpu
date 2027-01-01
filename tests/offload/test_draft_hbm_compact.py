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
"""Unit tests for compact HBM draft KV (TPU_RAIDEN_DRAFT_KV_HBM_SLOTS)."""

from __future__ import annotations

from collections import deque
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
)
from vllm.v1.core import kv_cache_utils as _vllm_kvc_utils
from vllm.v1.kv_cache_interface import FullAttentionSpec, MLAAttentionSpec
from vllm.v1.kv_offload.base import GPULoadStoreSpec, make_offload_key

if not hasattr(_vllm_kvc_utils, "get_kv_cache_groups"):
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_groups as _get_kv_cache_groups,
    )

    _vllm_kvc_utils.get_kv_cache_groups = _get_kv_cache_groups

from vllm_torchtpu.compilation.tpu_compiler import (
    _TPU_COMPILE_ENV_IGNORED,
    _tpu_compile_env_factors,
)
from vllm_torchtpu.distributed.kv_transfer.connector_metadata import (
    SendMeta,
    TPUConnectorMetadata,
)
from vllm_torchtpu.distributed.kv_transfer.raiden import pool_manifest as rpm
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PackedStage3StagingController,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.tags import (
    TAG_MM3_DRAFT_PACKED,
    TAG_MM3_PACKED,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPUConnector,
    TPURaidenConnectorScheduler,
)
from vllm_torchtpu.layers.adapter import cp_draft_attention as cda
from vllm_torchtpu.layers.core.attention_metadata import (
    AttentionMetadata,
    AttentionMetadataBuilderContext,
    stage_block_table_uploads,
)
from vllm_torchtpu.offload.draft_swa import (
    DraftHbmSlotDirectory,
    DraftSwaPrefixGuard,
    DraftSwaSidecarDirectory,
    attach_draft_swa_prefix_guard,
    min_draft_kv_hbm_slots,
)
from vllm_torchtpu.offload.raiden_connector import (
    RaidenLoadStoreSpec,
    RaidenOffloadingConnectorMetadata,
    TPURaidenOffloadingConnector,
    TPURaidenOffloadingScheduler,
)
from vllm_torchtpu.offload.raiden_staging import StagingRows
from vllm_torchtpu.runner.kv_cache_manager import (
    KVCacheManager,
    check_kv_caches_cover_block_ids,
)
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.spec_decode.dflash import DFlashProposer
from vllm_torchtpu.spec_decode.utils import DraftChunkInputs
from vllm_torchtpu.worker.tpu_worker import TPUWorker


class _FakeBlock:
    def __init__(self, block_id: int) -> None:
        self.block_id = block_id
        self.ref_cnt = 0


class _FakeBlocks:
    def __init__(self, group0: list[_FakeBlock]) -> None:
        self.blocks = (group0,)


class _FakeBlockPool:
    def __init__(self, num_blocks: int) -> None:
        self.blocks = [_FakeBlock(i) for i in range(num_blocks)]
        self.free_queue: deque[_FakeBlock] = deque(self.blocks[1:])

    def get_new_blocks(self, num_blocks: int) -> list[_FakeBlock]:
        out = [self.free_queue.popleft() for _ in range(num_blocks)]
        for b in out:
            b.ref_cnt = 1
        return out

    def free_blocks(self, ordered_blocks) -> None:
        for b in ordered_blocks:
            b.ref_cnt = max(0, b.ref_cnt - 1)
            if b.ref_cnt == 0:
                self.free_queue.append(b)


class _FakeKVCacheManager:
    def __init__(self, num_blocks: int = 128) -> None:
        self.block_pool = _FakeBlockPool(num_blocks)
        self.req_blocks: dict[str, list[_FakeBlock]] = {}
        self.computed_hits: dict[str, tuple[list[_FakeBlock], int]] = {}

    def get_blocks(self, req_id: str) -> _FakeBlocks | None:
        blks = self.req_blocks.get(req_id)
        return _FakeBlocks(blks) if blks is not None else None

    def truncate_computed_blocks(
        self, blocks: _FakeBlocks, safe_tokens: int
    ) -> _FakeBlocks:
        n_keep = safe_tokens // 1024
        return _FakeBlocks(list(blocks.blocks[0][:n_keep]))

    def get_computed_blocks(self, request, max_cache_hit_length=None):
        blks, n_tok = self.computed_hits.get(request.request_id, ([], 0))
        return _FakeBlocks(list(blks)), n_tok, n_tok

    def get_computed_blocks_for_connector(self, request, max_cache_hit_length=None):
        blks, n_tok = self.computed_hits.get(request.request_id, ([], 0))
        return _FakeBlocks(list(blks)), n_tok, n_tok, False

    def allocate_slots(
        self,
        request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks=None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids=(),
    ):
        cur = self.req_blocks.setdefault(request.request_id, [])
        if new_computed_blocks is not None and not cur:
            for b in new_computed_blocks.blocks[0]:
                b.ref_cnt += 1
                cur.append(b)
        total_tokens = (
            int(request.num_computed_tokens)
            + int(num_new_computed_tokens)
            + int(num_external_computed_tokens)
            + int(num_new_tokens)
            + int(num_lookahead_tokens)
        )
        need_blocks = max(0, (total_tokens + 1023) // 1024 - len(cur))
        fresh = self.block_pool.get_new_blocks(need_blocks)
        cur.extend(fresh)
        return _FakeBlocks(fresh)

    def free(self, request) -> None:
        blks = self.req_blocks.pop(request.request_id, [])
        self.block_pool.free_blocks(reversed(blks))

    def pop_blocks_for_free(self, request) -> list[_FakeBlock]:
        return self.req_blocks.pop(request.request_id, [])

    def evict_blocks(self, block_ids: set[int]) -> None:
        return None

    def reset_prefix_cache(self) -> bool:
        return True


def _make_req(
    req_id: str,
    *,
    num_prompt_tokens: int,
    num_tokens: int | None = None,
    num_computed_tokens: int = 0,
    kv_transfer_params=None,
):
    return SimpleNamespace(
        request_id=req_id,
        num_prompt_tokens=num_prompt_tokens,
        num_tokens=num_prompt_tokens if num_tokens is None else num_tokens,
        num_computed_tokens=num_computed_tokens,
        kv_transfer_params=kv_transfer_params,
    )


def test_directory_pins_lru_eviction_and_exhaustion():
    d = DraftHbmSlotDirectory(
        capacity=4, sliding_window=4096, logical_block_tokens=1024
    )
    d.pin_request_window("r1", [10, 11], window_start=0)
    d.pin_request_window("r2", [20, 21], window_start=0)
    assert d.active_slots == 4
    assert all(1 <= d.get_slot(b) <= 4 for b in (10, 11, 20, 21))
    assert d.get_slot(0) == 0

    # All 4 slots pinned: requesting another slot must fail loudly.
    with pytest.raises(RuntimeError, match="exhausted"):
        d.pin_request_window("r3", [30], window_start=0)

    # Unpin r1 -> its blocks become LRU-evictable while r2 stays pinned.
    d.unpin_request("r1")
    d.pin_request_window("r3", [30], window_start=0)
    assert d.has_slot(30)
    assert not d.has_slot(10)
    assert d.has_slot(20) and d.has_slot(21)
    assert d.evictions == 1
    updates = dict(d.take_slot_updates())
    assert updates[10] == 0
    assert 1 <= updates[30] <= 4


def test_directory_reallocation_quarantines_old_slot_for_urgent_store():
    d = DraftHbmSlotDirectory(
        capacity=3, sliding_window=4096, logical_block_tokens=1024
    )
    d.pin_request_window("r1", [10], window_start=0)
    old_slot = d.get_slot(10)
    assert old_slot == 1
    d.unpin_request("r1")
    d.take_slot_updates()

    # Same step: block 10 is reallocated by block_pool.get_new_blocks().
    d.on_blocks_reallocated([10])
    assert not d.has_slot(10)
    assert d.get_reallocated_old_slot(10) == old_slot

    # Allocating a fresh draft slot for block 10 (or another block) in the same
    # step MUST NOT reuse quarantined old_slot.
    d.pin_request_window("r2", [10, 11], window_start=0)
    new_slot_10 = d.get_slot(10)
    new_slot_11 = d.get_slot(11)
    assert old_slot not in (new_slot_10, new_slot_11)
    assert d.get_reallocated_old_slot(10) == old_slot

    # Draining step updates releases quarantine for the next step.
    updates = dict(d.take_slot_updates())
    assert updates[10] == new_slot_10
    assert updates[11] == new_slot_11
    d.pin_request_window("r3", [12], window_start=0)
    assert d.get_slot(12) == old_slot


def test_directory_async_deferred_free_keeps_pin_until_free_blocks():
    mgr = _FakeKVCacheManager(num_blocks=64)
    guard = attach_draft_swa_prefix_guard(
        mgr, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=5
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    # 5,100 tokens -> 5 blocks (0..4), first_swa(5099)=0 -> all 5 blocks pinned!
    req = _make_req("r1", num_prompt_tokens=5100)
    mgr.allocate_slots(req, num_new_tokens=5100)
    blks = mgr.get_blocks("r1").blocks[0]
    assert len(blks) == 5
    assert all(hbm_dir.is_pinned(b.block_id) for b in blks)

    # Async scheduling defers return via pop_blocks_for_free.
    popped = mgr.pop_blocks_for_free(req)
    assert all(hbm_dir.is_pinned(b.block_id) for b in popped)
    with pytest.raises(RuntimeError, match="exhausted"):
        hbm_dir.pin_request_window("r2", [99], window_start=0)

    # Draining deferred_frees calls block_pool.free_blocks -> unpins cleanly.
    mgr.block_pool.free_blocks(reversed(popped))
    assert not any(hbm_dir.is_pinned(b.block_id) for b in popped)
    hbm_dir.pin_request_window("r2", [99], window_start=0)
    assert hbm_dir.has_slot(99)


def test_chunked_prefill_allocates_tail_only_and_prefix_guard_truncates_missing():
    mgr = _FakeKVCacheManager(num_blocks=128)
    guard = attach_draft_swa_prefix_guard(
        mgr, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=16
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    # 20-block prompt (20,480 tokens): first_swa(20479) = (20479-4095)//1024 = 16.
    req_long = _make_req("long", num_prompt_tokens=20480, num_computed_tokens=0)
    # Chunk 1: first 8 blocks (0..7) -> all < 16 -> ZERO draft slots allocated!
    mgr.allocate_slots(req_long, num_new_tokens=8192)
    assert hbm_dir.active_slots == 0

    # Chunk 2: blocks 8..15 -> still < 16 -> ZERO draft slots allocated!
    req_long.num_computed_tokens = 8192
    mgr.allocate_slots(req_long, num_new_tokens=8192)
    assert hbm_dir.active_slots == 0

    # Final chunk: blocks 16..19 -> ONLY 4 tail blocks get draft slots!
    req_long.num_computed_tokens = 16384
    mgr.allocate_slots(req_long, num_new_tokens=4096)
    long_blocks = mgr.get_blocks("long").blocks[0]
    assert len(long_blocks) == 20
    assert hbm_dir.active_slots == 4
    for idx in range(16):
        assert not hbm_dir.has_slot(long_blocks[idx].block_id)
    for idx in range(16, 20):
        assert hbm_dir.has_slot(long_blocks[idx].block_id)

    # Control 1: returning continuation (21,504 tok, first_swa=17) hits all 20 blocks
    # cleanly with ZERO truncation because blocks 17..19 have live draft slots!
    req_cont = _make_req("cont", num_prompt_tokens=21504)
    mgr.computed_hits["cont"] = (long_blocks, 20480)
    _, hit_cont, _ = mgr.get_computed_blocks(req_cont)
    assert hit_cont == 20480
    assert guard.truncations == 0

    # Control 2: shorter fork (12,288 tok, first_swa=8) hitting blocks 0..11 must
    # truncate right at block 8 (8,192 tok) because block 8 has no draft slot!
    req_fork = _make_req("fork", num_prompt_tokens=12288)
    mgr.computed_hits["fork"] = (long_blocks[:12], 12288)
    _, hit_fork, _ = mgr.get_computed_blocks(req_fork)
    assert hit_fork == 8192
    assert guard.truncations == 1

    # Evicting slot of block 18 truncates continuation at block 18 (18,432 tok).
    mgr.free(req_long)
    b18 = long_blocks[18].block_id
    hbm_dir.release_blocks([b18])
    assert not hbm_dir.has_slot(b18)
    _, hit_after_evict, _ = mgr.get_computed_blocks(req_cont)
    assert hit_after_evict == 18 * 1024
    assert guard.truncations == 2


def test_align_permutation_releases_fresh_outside_window_and_pins_new_window():
    d = DraftHbmSlotDirectory(
        capacity=16, sliding_window=4096, logical_block_tokens=1024
    )
    # Initial allocation puts blocks [1..10], window_start=6 -> slots for 7..10.
    d.pin_request_window("r1", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], window_start=6)
    assert {b for b in range(1, 11) if d.has_slot(b)} == {7, 8, 9, 10}
    # Host-order permutation swaps blocks 5,6 with 9,10 across first_swa=6.
    d.pin_request_window(
        "r1",
        [1, 2, 3, 4, 9, 10, 7, 8, 5, 6],
        window_start=6,
        release_fresh_outside_window=True,
    )
    assert {b for b in range(1, 11) if d.has_slot(b)} == {5, 6, 7, 8}
    assert d.active_slots == 4


def _make_valid_compact_vllm_config(
    *,
    max_num_seqs: int = 64,
    dcp: int = 8,
    pp: int = 1,
    is_block_outermost: bool = False,
    kv_transfer_config=None,
):
    class _Layout:
        pass

    layout = _Layout()
    layout.is_block_outermost = is_block_outermost
    if kv_transfer_config is None:
        kv_transfer_config = SimpleNamespace(
            kv_connector="TPUMultiConnector",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "TPURaidenConnector",
                        "kv_connector_extra_config": {
                            "packed_staging_rows": 1024,
                            "draft_kv_swa_cap": True,
                        },
                    },
                    {
                        "kv_connector": "TPURaidenOffloadingConnector",
                        "kv_connector_extra_config": {
                            "draft_kv_swa_cap": True,
                        },
                    },
                ]
            },
        )
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=True,
            max_num_seqs=max_num_seqs,
        ),
        speculative_config=SimpleNamespace(
            draft_model_config=SimpleNamespace(hf_config=None)
        ),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp,
            pipeline_parallel_size=pp,
        ),
        cache_config=SimpleNamespace(
            block_size=128,
            num_gpu_blocks_override=None,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
        kv_transfer_config=kv_transfer_config,
    )


def _make_compact_kv_spec(
    *,
    target_bytes_per_layer: int = 4_700_160 // 60,
    draft_bytes_per_layer: int = 655_360 // 5,
):
    kv_spec = {}
    for i in range(60):
        kv_spec[f"model.layers.{i}.self_attn.mla"] = MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.uint8,
            page_size_padded=target_bytes_per_layer,
        )
    for i in range(5):
        kv_spec[f"draft_model.layers.{i}.self_attn.attn"] = FullAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            page_size_padded=draft_bytes_per_layer,
            sliding_window=4096,
        )
    return kv_spec


def test_compact_draft_hbm_sizing_math_and_explicit_override(monkeypatch):
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "1")
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_HBM_SLOTS", "2048")

    target_bytes_per_layer = 4_700_160 // 60
    draft_bytes_per_layer = 655_360 // 5
    kv_spec = _make_compact_kv_spec(
        target_bytes_per_layer=target_bytes_per_layer,
        draft_bytes_per_layer=draft_bytes_per_layer,
    )
    vllm_config = _make_valid_compact_vllm_config()
    runner = SimpleNamespace(vllm_config=vllm_config, _unified_kv_layout=False)
    mgr = KVCacheManager(runner)
    mgr._last_kv_cache_spec = kv_spec

    # Real Prefill available HBM that yielded 9,716 uniform blocks.
    uniform_n = 9716
    t_target = target_bytes_per_layer * 60
    t_draft = draft_bytes_per_layer * 5
    avail = uniform_n * (t_target + t_draft)

    worker = SimpleNamespace(
        model_runner=SimpleNamespace(kv_cache_manager=mgr),
        cache_config=vllm_config.cache_config,
    )
    scaled = TPUWorker._maybe_scale_compact_draft_hbm_memory(worker, avail)
    expected_n = (avail - 2049 * t_draft) // t_target
    assert scaled // (t_target + t_draft) == expected_n
    assert expected_n == uniform_n + 1069

    # Explicit user override that fits must NOT be mutated.
    vllm_config.cache_config.num_gpu_blocks_override = 10000
    ret = TPUWorker._maybe_scale_compact_draft_hbm_memory(worker, avail)
    assert ret == avail
    assert vllm_config.cache_config.num_gpu_blocks_override == 10000

    # Explicit user override that overflows must fail fast and report max.
    vllm_config.cache_config.num_gpu_blocks_override = expected_n + 10
    with pytest.raises(ValueError, match=f"max fitting target blocks is {expected_n}"):
        TPUWorker._maybe_scale_compact_draft_hbm_memory(worker, avail)

    # Capacity below min_draft_kv_hbm_slots must fail fast.
    vllm_config.cache_config.num_gpu_blocks_override = None
    assert (
        min_draft_kv_hbm_slots(
            max_num_seqs=64, sliding_window=4096, logical_block_tokens=1024
        )
        == 384
    )
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_HBM_SLOTS", "200")
    with pytest.raises(ValueError, match="smaller than the minimum required 384"):
        mgr.compact_draft_hbm_sizing_info()


def test_compact_sizing_rejects_unsupported_configs(monkeypatch):
    monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
    monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "0")
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_HBM_SLOTS", "512")
    kv_spec = _make_compact_kv_spec()

    def _run(cfg, *, unified: bool = False):
        runner = SimpleNamespace(vllm_config=cfg, _unified_kv_layout=unified)
        mgr = KVCacheManager(runner)
        mgr._last_kv_cache_spec = kv_spec
        return mgr.compact_draft_hbm_sizing_info()

    # No kv_transfer_config -> must reject (LUT would stay all zeros).
    cfg_no_tc = _make_valid_compact_vllm_config()
    cfg_no_tc.kv_transfer_config = None
    with pytest.raises(ValueError, match="supported Raiden connector"):
        _run(cfg_no_tc)

    # Unsupported connector -> must reject.
    with pytest.raises(ValueError, match="does not support connector"):
        _run(
            _make_valid_compact_vllm_config(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="NixlConnector", kv_connector_extra_config={}
                )
            )
        )

    # String "false" for draft_kv_swa_cap must NOT be treated as truthy.
    with pytest.raises(ValueError, match="draft_kv_swa_cap=true"):
        _run(
            _make_valid_compact_vllm_config(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="TPURaidenOffloadingConnector",
                    kv_connector_extra_config={"draft_kv_swa_cap": "false"},
                )
            )
        )

    # Legacy whole-pool Raiden Stage-3 (packed_staging_rows=0) must reject.
    with pytest.raises(ValueError, match="packed_staging_rows > 0"):
        _run(
            _make_valid_compact_vllm_config(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="TPURaidenConnector",
                    kv_connector_extra_config={
                        "packed_staging_rows": 0,
                        "draft_kv_swa_cap": True,
                    },
                )
            )
        )

    # Unified KV layout, block-outermost layout, PP>1, and DCP<=1 must reject.
    with pytest.raises(ValueError, match="unified KV"):
        _run(_make_valid_compact_vllm_config(), unified=True)
    with pytest.raises(ValueError, match="block-major"):
        _run(_make_valid_compact_vllm_config(is_block_outermost=True))
    with pytest.raises(ValueError, match="pipeline_parallel_size=1"):
        _run(_make_valid_compact_vllm_config(pp=2))
    with pytest.raises(ValueError, match="decode_context_parallel_size > 1"):
        _run(_make_valid_compact_vllm_config(dcp=1))


def test_compile_env_factors_include_hbm_slots(monkeypatch):
    assert "TPU_RAIDEN_DRAFT_KV_HBM_SLOTS" not in _TPU_COMPILE_ENV_IGNORED
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_HBM_SLOTS", "0")
    f0 = _tpu_compile_env_factors()
    monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_HBM_SLOTS", "2048")
    f2048 = _tpu_compile_env_factors()
    assert f0["TPU_RAIDEN_DRAFT_KV_HBM_SLOTS"] == 0
    assert f2048["TPU_RAIDEN_DRAFT_KV_HBM_SLOTS"] == 2048


def test_cover_check_accepts_compact_draft_and_rejects_undersized():
    target_spec = FullAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    draft_spec = FullAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
        sliding_window=4096,
    )
    specs = {"target": target_spec, "draft": draft_spec}
    tensors = [
        SimpleNamespace(layers=["target"], size=1000),
        SimpleNamespace(layers=["draft"], size=1000),
    ]
    kv_caches = {
        "target": torch.zeros((100, 128)),
        "draft": torch.zeros((17, 128)),
    }
    check_kv_caches_cover_block_ids(
        kv_caches,
        tensors,
        100,
        specs.__getitem__,
        compact_draft_layers={"draft"},
        draft_num_blocks=17,
    )
    kv_caches["draft"] = torch.zeros((16, 128))
    with pytest.raises(ValueError, match="draft"):
        check_kv_caches_cover_block_ids(
            kv_caches,
            tensors,
            100,
            specs.__getitem__,
            compact_draft_layers={"draft"},
            draft_num_blocks=17,
        )


def test_cp_draft_attention_null_slot_drop_and_compact_bit_exact_parity():
    dcp = 8
    head_ranks = 2
    page = 128
    head_dim = 128
    packing = 4 // jnp.dtype(jnp.float8_e4m3fn).itemsize
    words = -(-2 * (dcp // head_ranks) // packing)

    rng = np.random.default_rng(7)
    # 7 logical blocks = 7,168 tokens; sliding_window=4096 ->
    # first_swa(6500) = (6500 - 4095) // 1024 = 2 -> active tail blocks [2..6].
    num_tokens = 6500
    seq_len_write = np.array([num_tokens], np.int32)
    cu_write = jnp.asarray([0, num_tokens], jnp.int32)

    # Full cache [20] with target block IDs [10, 11, 12, 13, 14, 15, 16].
    full_tables = jnp.asarray([10, 11, 12, 13, 14, 15, 16], jnp.int32)
    # Compact cache [8] (slots 1..7, slot 0 = sentinel): blocks 0..1 unassigned (0),
    # active tail blocks 2..6 mapped to scattered slots [4, 5, 2, 7, 3].
    compact_tables = jnp.asarray([0, 0, 4, 5, 2, 7, 3], jnp.int32)

    keys = jnp.asarray(rng.standard_normal((1, num_tokens, 1, head_dim)), jnp.bfloat16)
    values = jnp.asarray(
        rng.standard_normal((1, num_tokens, 1, head_dim)), jnp.bfloat16
    )
    # Query for draft forward (5 tokens at end of sequence).
    q_block = 5
    q = jnp.asarray(rng.standard_normal((q_block, 4, head_dim)), jnp.bfloat16)
    cu_q = jnp.asarray([0, q_block], jnp.int32)
    seq_len_read = jnp.asarray([num_tokens + q_block], jnp.int32)

    for rank in (0, 1):
        full_cache = jnp.zeros((20, page, words, packing, head_dim), jnp.float8_e4m3fn)
        compact_cache = jnp.zeros(
            (8, page, words, packing, head_dim), jnp.float8_e4m3fn
        )
        # Put non-zero canary in sentinel slot 0 to prove slot 0 is never clobbered.
        canary = jnp.full(
            (page, words, packing, head_dim), 1.5, dtype=jnp.float8_e4m3fn
        )
        compact_cache = compact_cache.at[0].set(canary)

        kw_w = dict(
            dcp=dcp,
            head_ranks=head_ranks,
            rank=jnp.int32(rank),
            k_scale=0.5,
            v_scale=0.5,
            interpret=True,
        )
        full_written = cda.write_layers(
            [full_cache],
            keys,
            values,
            jnp.asarray(seq_len_write),
            full_tables,
            cu_write,
            **kw_w,
        )[0]
        compact_written = cda.write_layers(
            [compact_cache],
            keys,
            values,
            jnp.asarray(seq_len_write),
            compact_tables,
            cu_write,
            **kw_w,
        )[0]

        # Sentinel slot 0 must remain bit-exact untouched!
        np.testing.assert_array_equal(
            np.asarray(compact_written[0].astype(jnp.float32)),
            np.asarray(canary.astype(jnp.float32)),
        )

        # Attention outputs over the sliding window must be bit-exact identical!
        kw_r = dict(
            head_ranks=head_ranks,
            max_query_len=q_block,
            sliding_window=4096,
            sm_scale=float(head_dim**-0.5),
            dcp=dcp,
            rank=jnp.int32(rank),
            k_scale=0.5,
            v_scale=0.5,
            interpret=True,
        )
        out_full, lse_full = cda.attend_cached(
            q, full_written, seq_len_read, full_tables, cu_q, **kw_r
        )
        out_compact, lse_compact = cda.attend_cached(
            q, compact_written, seq_len_read, compact_tables, cu_q, **kw_r
        )
        np.testing.assert_array_equal(
            np.asarray(out_compact.astype(jnp.float32)),
            np.asarray(out_full.astype(jnp.float32)),
        )
        np.testing.assert_array_equal(np.asarray(lse_compact), np.asarray(lse_full))


def test_pool_manifest_allows_compact_draft_only_when_enabled():
    named = {
        "model.layers.0.self_attn.mla.kv_cache": torch.zeros(
            (64, 128, 2, 256), dtype=torch.bfloat16
        ),
        "model.layers.0.self_attn.mla.index_cache": torch.zeros(
            (64, 128, 4, 128), dtype=torch.uint8
        ),
        "draft_model.layers.0.self_attn.attn": torch.zeros(
            (17, 128, 2, 4, 128), dtype=torch.float8_e4m3fn
        ),
        "draft_model.layers.1.self_attn.attn": torch.zeros(
            (17, 128, 2, 4, 128), dtype=torch.float8_e4m3fn
        ),
    }
    with pytest.raises(rpm.ManifestError, match="disagree on num_blocks"):
        rpm.build_minimax_m3_pool_manifest(
            named_kv_caches=named,
            raw_tensors=(),
            block_size_tokens=128,
            allow_compact_draft=False,
        )
    manifest = rpm.build_minimax_m3_pool_manifest(
        named_kv_caches=named,
        raw_tensors=(),
        block_size_tokens=128,
        allow_compact_draft=True,
    )
    by_tag = {p.tag: p.num_blocks for p in manifest.pools}
    assert by_tag[rpm.TAG_MM3_KV] == 64
    assert by_tag[rpm.TAG_MM3_DRAFT] == 17


def test_stage3_packed_controller_translates_draft_pack_and_unpack(monkeypatch):
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging as ps

    monkeypatch.setattr(ps, "record_fence_event", lambda: object())
    monkeypatch.setattr(ps, "synchronize_tensors", lambda *_a, **_kw: None)
    packed_calls: list[tuple[str, list[int], list[int]]] = []
    unpacked_calls: list[tuple[str, list[int], list[int]]] = []

    class _FakeStaging:
        def __init__(self, name: str) -> None:
            self.name = name
            self.tensor = torch.zeros((16, 64), dtype=torch.int8)
            self.pools = [torch.zeros((8, 64), dtype=torch.int8)]

        def pack(self, blocks: list[int], rows: list[int]) -> None:
            packed_calls.append((self.name, list(blocks), list(rows)))

        def unpack(self, rows: list[int], blocks: list[int]) -> None:
            unpacked_calls.append((self.name, list(rows), list(blocks)))

    runner = SimpleNamespace()
    TPUModelRunner.init_draft_hbm_slot_lut(
        runner,
        num_target_blocks=64,
        draft_num_blocks=17,
        draft_layer_names={"draft_0"},
    )
    TPUModelRunner.apply_draft_hbm_slot_updates(
        runner, [(50, 4), (51, 9), (52, 2), (53, 12)]
    )

    def translate(ids, ctx=""):
        return TPUModelRunner.translate_draft_hbm_block_ids(runner, ids, ctx)

    ctrl = PackedStage3StagingController(
        tag=TAG_MM3_PACKED,
        staging=_FakeStaging("target"),
        rows=StagingRows(16),
        draft_tag=TAG_MM3_DRAFT_PACKED,
        draft_staging=_FakeStaging("draft"),
        draft_rows=StagingRows(16),
        draft_sliding_window=4096,
        draft_block_translator=translate,
    )
    # 8-block prompt (8,192 tokens): first_swa(8192)=4 -> tail target blocks [50..53]
    # must translate to draft slots [4, 9, 2, 12]!
    meta = SendMeta(
        uuid=1,
        local_block_ids=[46, 47, 48, 49, 50, 51, 52, 53],
        expiration_time=9e9,
        num_tokens=8192,
    )
    ctrl.enqueue_sends(
        reqs_to_send={"req1": meta},
        page_tokens=128,
        src_dcp_size=8,
        terminal_sends={},
        registered_sends={},
    )
    ctrl.drain_pending_sends(
        page_tokens=128,
        src_dcp_size=8,
        transfer_rank=0,
        transfer_parallelism=8,
        row_bytes=4096,
        draft_row_bytes=4096,
        register_one=lambda *_args: True,
    )
    draft_pack = [c for c in packed_calls if c[0] == "draft"]
    assert len(draft_pack) == 1
    assert draft_pack[0][1] == [4, 9, 2, 12]

    # Consumer unpack: target blocks [48, 49, 50, 51, 52, 53] with draft_offset=2
    # must unpack draft rows into draft slots [4, 9, 2, 12]!
    ctrl.recv_rows["req2"] = [0, 1, 2, 3, 4, 5]
    ctrl.draft_recv_rows["req2"] = [0, 1, 2, 3]
    ctrl.draft_local_offsets["req2"] = 2
    ctrl.handle_transfer_outcomes(
        done_recving=["req2"],
        failed_recving=[],
        expired_uncertain=set(),
        finished_loads_pending_cleanup=set(),
        load_block_ids={"req2": [48, 49, 50, 51, 52, 53]},
    )
    draft_unpack = [c for c in unpacked_calls if c[0] == "draft"]
    assert len(draft_unpack) == 1
    assert draft_unpack[0][2] == [4, 9, 2, 12]

    # Unassigned target block (slot 0) must fail loudly instead of writing slot 0.
    with pytest.raises(RuntimeError, match="null draft slot 0"):
        translate([46], "test")


def test_stage_block_table_uploads_and_dflash_ctx_metadata_translate_lut():
    runner = SimpleNamespace(
        device=torch.device("cpu"),
        _registered_h2d_sources=set(),
        _free_h2d_sources={},
        _unfenced_h2d_sources=[],
        _unified_kv_layout=False,
        _staged_block_tables_reuse={},
    )
    TPUModelRunner.init_draft_hbm_slot_lut(
        runner,
        num_target_blocks=64,
        draft_num_blocks=17,
        draft_layer_names={"draft_0", "draft_1"},
    )
    TPUModelRunner.apply_draft_hbm_slot_updates(runner, [(10, 3), (11, 7)])

    cpu_bt = torch.tensor([[5, 10, 11, 0], [0, 0, 0, 0]], dtype=torch.int32)
    bt_obj = SimpleNamespace(
        max_num_blocks_per_req=4,
        get_cpu_tensor=lambda: cpu_bt,
    )
    builder = SimpleNamespace(
        kv_cache_group_id=0,
        is_mamba_group=False,
        _block_table_geometry=lambda _ctx: (bt_obj, 4),
    )
    runner.attn_groups = [[SimpleNamespace(metadata_builders=[builder])]]
    runner.input_batch = SimpleNamespace(block_table=[bt_obj])

    ctx = AttentionMetadataBuilderContext(
        num_reqs=1,
        start_index=0,
        use_max_model_len=True,
        seq_lens=torch.tensor([3000, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3000, 3000], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    stage_block_table_uploads(
        runner,
        ctx,
        num_reqs_padded=2,
        gids={0},
        block_id_lut=runner._draft_hbm_slot_lut,
        cache_tag="draft",
    )
    assert ctx.staged_block_tables is not None
    assert ctx.staged_block_tables[0].tolist() == [0, 3, 7, 0, 0, 0, 0, 0]

    # DFlashProposer._build_draft_layer_metadata must translate AND preserve shared
    # AttentionMetadata object identity across draft layers for _one_kv_write_op.
    shared_md = AttentionMetadata(
        input_positions=torch.zeros(4, dtype=torch.int32),
        block_tables=torch.tensor([5, 10, 11, 0, 0, 0, 0, 0], dtype=torch.int32),
        seq_lens=torch.tensor([3000, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 3000, 3000], dtype=torch.int32),
        request_distribution=torch.tensor([0, 0, 1], dtype=torch.int32),
    )
    chunk = DraftChunkInputs(
        input_ids=torch.zeros(4, dtype=torch.int32),
        aux_hidden_states=(),
        position_ids=torch.zeros(4, dtype=torch.int32),
        query_start_loc_np=np.array([0, 4], dtype=np.int32),
        attn_metadata={"draft_0": shared_md, "draft_1": shared_md},
        attn_ctx=ctx,
        num_reqs=1,
        start_index=0,
    )
    proposer = SimpleNamespace(
        runner=runner,
        draft_model=SimpleNamespace(
            get_draft_kv_cache_layer_names=lambda: ["draft_0", "draft_1"]
        ),
    )
    out_mds = DFlashProposer._build_draft_layer_metadata(
        proposer, chunk.attn_metadata, chunk=chunk
    )
    assert len(out_mds) == 2
    assert out_mds[0] is out_mds[1]
    assert out_mds[0].block_tables.tolist() == [0, 3, 7, 0, 0, 0, 0, 0]

    with pytest.raises(ValueError, match="requires chunk"):
        DFlashProposer._build_draft_layer_metadata(
            proposer, chunk.attn_metadata, chunk=None
        )


def test_offload_connector_bind_metadata_applies_slot_updates():
    runner = SimpleNamespace()
    TPUModelRunner.init_draft_hbm_slot_lut(
        runner,
        num_target_blocks=32,
        draft_num_blocks=9,
        draft_layer_names={"draft_0"},
    )
    runner.apply_draft_hbm_slot_updates = lambda updates: (
        TPUModelRunner.apply_draft_hbm_slot_updates(runner, updates)
    )
    conn = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
    conn._connector_metadata = None
    conn._runner = None
    conn.register_runner(runner)

    meta = RaidenOffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={},
        draft_hbm_slot_updates=[(12, 5), (15, 8)],
    )
    conn.bind_connector_metadata(meta)
    assert int(runner._draft_hbm_slot_lut[12]) == 5
    assert int(runner._draft_hbm_slot_lut[15]) == 8

    # Real TPUConnector.bind_connector_metadata path (Stage-3 without offload).
    tpu_worker = SimpleNamespace(runner=runner)
    tpu_conn = TPUConnector.__new__(TPUConnector)
    tpu_conn._connector_metadata = None
    tpu_conn.connector_worker = tpu_worker
    tpu_meta = TPUConnectorMetadata(draft_hbm_slot_updates=[(12, 0), (18, 4)])
    tpu_conn.bind_connector_metadata(tpu_meta)
    assert int(runner._draft_hbm_slot_lut[12]) == 0
    assert int(runner._draft_hbm_slot_lut[18]) == 4


def test_slot_exhaustion_backpressures_without_crashing_and_window_shift_succeeds():
    # max_num_seqs=4 -> min_slots = 4 * 6 = 24.
    mgr = _FakeKVCacheManager(num_blocks=256)
    guard = attach_draft_swa_prefix_guard(
        mgr, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=24
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    # 4 running requests of 20,480 tokens pin 4 * 4 = 16 slots.
    running = []
    for i in range(4):
        req = _make_req(f"run-{i}", num_prompt_tokens=20480)
        assert mgr.allocate_slots(req, num_new_tokens=20480) is not None
        running.append(req)
    assert hbm_dir.pinned_blocks == 16

    # 1st WAITING_FOR_REMOTE_KVS async load pins 4 + reserves 1 first-step slot
    # -> 20 pinned + 1 reserved = 21/24 (3 remaining < 4+1 needed for 2nd load).
    rem0 = _make_req("rem-0", num_prompt_tokens=20480)
    assert (
        mgr.allocate_slots(rem0, num_new_tokens=0, num_external_computed_tokens=20480)
        is not None
    )
    assert hbm_dir.pinned_blocks == 20

    # 2nd WAITING_FOR_REMOTE_KVS must backpressure (return None) instead of raising.
    rem1 = _make_req("rem-1", num_prompt_tokens=20480)
    assert (
        mgr.allocate_slots(rem1, num_new_tokens=0, num_external_computed_tokens=20480)
        is None
    )
    assert mgr.get_blocks("rem-1") is None

    # Fill the remaining 3 free slots after freeing rem-0 so 24/24 are pinned
    # (0 free, 0 unpinned), then verify a running request's self-balancing
    # window shift succeeds at 100% slot utilization!
    rem0_ids = [b.block_id for b in mgr.get_blocks("rem-0").blocks[0]]
    mgr.free(rem0)
    mgr.evict_blocks(set(rem0_ids))
    hbm_dir.take_slot_updates()
    r0 = running[0]
    r0.num_computed_tokens = 20480
    r0.num_tokens = 20481
    # now 21 blocks (16..20)
    assert mgr.allocate_slots(r0, num_new_tokens=1) is not None
    filler = _make_req("fill", num_prompt_tokens=7168)
    # 4 tail blocks -> 21 pinned
    assert mgr.allocate_slots(filler, num_new_tokens=7168) is not None
    filler2 = _make_req("fill2", num_prompt_tokens=3072)
    # +3 -> 24/24 pinned
    assert mgr.allocate_slots(filler2, num_new_tokens=3072) is not None
    assert hbm_dir.pinned_blocks == 24
    # Once prev_computed clears spec_slack past block 16 (first_swa(21520-16)=17),
    # block 16 unpins (releasable_by_self=1) paying for block 21!
    r0.num_computed_tokens = 21520
    r0.num_tokens = 21521
    assert mgr.allocate_slots(r0, num_new_tokens=1) is not None
    assert hbm_dir.pinned_blocks == 24


def test_can_satisfy_alloc_excludes_adopted_local_hit_blocks_probe_a():
    # Probe [A], M=8: R1 (4096 tok) finishes leaving 4 unpinned window slots,
    # R_run pins the other 4 (free=0). R2 hits R1's 4 blocks and needs 1 new
    # block -> must return None instead of crashing in _allocate_slot().
    mgr = _FakeKVCacheManager(num_blocks=64)
    guard = attach_draft_swa_prefix_guard(
        mgr, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=8
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    r1 = _make_req("r1", num_prompt_tokens=4096)
    assert mgr.allocate_slots(r1, num_new_tokens=4096) is not None
    r1_blocks = list(mgr.get_blocks("r1").blocks[0])
    mgr.free(r1)  # 4 unpinned slots in _block_to_slot

    r_run = _make_req("r_run", num_prompt_tokens=4096)
    # 4 pinned, 0 free
    assert mgr.allocate_slots(r_run, num_new_tokens=4096) is not None
    assert hbm_dir.active_slots == 8
    assert hbm_dir.pinned_blocks == 4

    r2 = _make_req("r2", num_prompt_tokens=5120)
    mgr.computed_hits["r2"] = (r1_blocks, 4096)
    hit_blocks, num_local, _ = mgr.get_computed_blocks(r2)
    assert num_local == 4096
    # Adopting r1_blocks will re-pin all 4 unpinned slots -> 0 left for block 4!
    assert (
        mgr.allocate_slots(
            r2,
            num_new_tokens=1024,
            num_new_computed_tokens=4096,
            new_computed_blocks=hit_blocks,
        )
        is None
    )
    assert mgr.get_blocks("r2") is None


def test_async_load_first_step_reserve_prevents_deadlock_probe_b():
    # Probe [B], M=16, P=8192, ext=8191: each async load pins 4 blocks and
    # reserves 1 slot for its first post-load step (1 + K lookahead).
    mgr = _FakeKVCacheManager(num_blocks=128)
    guard = attach_draft_swa_prefix_guard(
        mgr, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=16
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    loaded_reqs = []
    for i in range(3):
        req = _make_req(f"load-{i}", num_prompt_tokens=8192)
        assert (
            mgr.allocate_slots(req, num_new_tokens=0, num_external_computed_tokens=8191)
            is not None
        )
        req.num_computed_tokens = 8191
        loaded_reqs.append(req)
    assert hbm_dir.pinned_blocks == 12

    # 4th async load would need 4 + 1 = 5 > 1 remaining slot -> backpressured!
    req4 = _make_req("load-3", num_prompt_tokens=8192)
    assert (
        mgr.allocate_slots(req4, num_new_tokens=0, num_external_computed_tokens=8191)
        is None
    )

    # All 3 loaded requests MUST make forward progress on their first compute
    # step (num_new_tokens=1, num_lookahead_tokens=7) with zero deadlock!
    for req in loaded_reqs:
        assert (
            mgr.allocate_slots(req, num_new_tokens=1, num_lookahead_tokens=7)
            is not None
        )
    assert hbm_dir.pinned_blocks == 15
    assert hbm_dir._async_load_reserves == {}


def test_already_computed_local_hit_never_receives_fresh_slot_and_preempt_resume():
    mgr = _FakeKVCacheManager(num_blocks=128)
    guard = attach_draft_swa_prefix_guard(
        mgr, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=32
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    # R1 (P=20,480): first_swa(20480)=16 -> only blocks 16..19 get draft slots.
    r1 = _make_req("r1", num_prompt_tokens=20480)
    assert mgr.allocate_slots(r1, num_new_tokens=20480) is not None
    r1_blocks = mgr.get_blocks("r1").blocks[0]
    assert not hbm_dir.has_slot(r1_blocks[3].block_id)

    # R2 (P=8,191): first_swa(8191) = (8191 - 4095)//1024 = 4.
    # Guard truncates R2's 7-block local hit to 4 blocks (4,096 tok, blocks 0..3).
    r2 = _make_req("r2", num_prompt_tokens=8191)
    mgr.computed_hits["r2"] = (r1_blocks[:7], 7 * 1024)
    hit_blocks, num_local, _ = mgr.get_computed_blocks(r2)
    assert num_local == 4096
    assert (
        mgr.allocate_slots(
            r2,
            num_new_tokens=8191 - 4096,
            num_new_computed_tokens=4096,
            new_computed_blocks=hit_blocks,
        )
        is not None
    )
    # Already-computed block 3 MUST remain slotless so has_slot() never lies!
    assert not hbm_dir.has_slot(r1_blocks[3].block_id)

    # R3 (P=8,190): first_swa(8190)=3 -> guard MUST see block 3 missing and
    # truncate to 3,072 tokens instead of serving garbage draft KV!
    r3 = _make_req("r3", num_prompt_tokens=8190)
    mgr.computed_hits["r3"] = (r1_blocks[:4], 4096)
    _, hit_r3, _ = mgr.get_computed_blocks(r3)
    assert hit_r3 == 3072

    # Preempt-resume of a long sequence (P=4,096, num_tokens=20,480) hitting
    # slotless blocks 0..7 must NOT assign fresh slots to blocks 0..7.
    r_res = _make_req("r_res", num_prompt_tokens=4096, num_tokens=20480)
    mgr.computed_hits["r_res"] = (r1_blocks[:8], 8192)
    res_hit, res_local, _ = mgr.get_computed_blocks(r_res)
    assert res_local == 8192
    assert (
        mgr.allocate_slots(
            r_res,
            num_new_tokens=4096,
            num_new_computed_tokens=8192,
            new_computed_blocks=res_hit,
        )
        is not None
    )
    for idx in range(8):
        assert not hbm_dir.has_slot(r1_blocks[idx].block_id)

    # Direct alloc_start guard: even when window_start < alloc_start, slotless
    # blocks below alloc_start never receive fresh slots.
    d_direct = DraftHbmSlotDirectory(
        capacity=8, sliding_window=4096, logical_block_tokens=1024
    )
    d_direct.pin_request_window("direct", [1, 2, 3, 4], window_start=1, alloc_start=3)
    assert not d_direct.has_slot(2)
    assert d_direct.has_slot(4)


def test_evict_blocks_and_reset_prefix_cache_release_unpinned_slots():
    mgr = _FakeKVCacheManager(num_blocks=64)
    guard = attach_draft_swa_prefix_guard(
        mgr, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=16
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    r1 = _make_req("r1", num_prompt_tokens=2048)
    r2 = _make_req("r2", num_prompt_tokens=2048)
    assert mgr.allocate_slots(r1, num_new_tokens=2048) is not None
    assert mgr.allocate_slots(r2, num_new_tokens=2048) is not None
    r1_ids = [b.block_id for b in mgr.get_blocks("r1").blocks[0]]
    r2_ids = [b.block_id for b in mgr.get_blocks("r2").blocks[0]]
    hbm_dir.take_slot_updates()

    # Unpin r1, keep r2 pinned. evict_blocks must release only unpinned r1[0].
    mgr.free(r1)
    mgr.evict_blocks({r1_ids[0], r2_ids[0]})
    assert not hbm_dir.has_slot(r1_ids[0])
    assert hbm_dir.has_slot(r1_ids[1])
    assert hbm_dir.has_slot(r2_ids[0])
    evict_updates = dict(hbm_dir.take_slot_updates())
    assert evict_updates[r1_ids[0]] == 0

    # reset_prefix_cache must release remaining unpinned r1[1], preserving pinned r2.
    assert mgr.reset_prefix_cache() is True
    assert not hbm_dir.has_slot(r1_ids[1])
    assert all(hbm_dir.has_slot(bid) for bid in r2_ids)
    reset_updates = dict(hbm_dir.take_slot_updates())
    assert reset_updates[r1_ids[1]] == 0


def test_offload_urgent_vs_normal_store_and_slotless_victim_skip(monkeypatch):
    hbm_dir = DraftHbmSlotDirectory(
        capacity=8, sliding_window=4096, logical_block_tokens=1024
    )
    # Victim block 10 has slot 1; victim block 20 (root block) has NO slot.
    hbm_dir.pin_request_window("victim", [10], window_start=0)
    old_slot_10 = hbm_dir.get_slot(10)
    assert old_slot_10 == 1
    hbm_dir.unpin_request("victim")
    hbm_dir.take_slot_updates()

    # Both 10 and 20 are reallocated in the same step and given fresh slots!
    hbm_dir.on_blocks_reallocated([10, 20])
    hbm_dir.pin_request_window("new_req", [10, 20], window_start=0)
    new_slot_10 = hbm_dir.get_slot(10)
    new_slot_20 = hbm_dir.get_slot(20)
    assert new_slot_10 != old_slot_10
    assert new_slot_20 > 0
    # Slotless victim 20 MUST return 0 (not new_slot_20!).
    assert hbm_dir.get_reallocated_old_slot(10) == old_slot_10
    assert hbm_dir.get_reallocated_old_slot(20) == 0

    # Exercise real TPURaidenOffloadingScheduler.build_connector_meta store translation.
    guard = DraftSwaPrefixGuard(
        sliding_window=4096, logical_block_tokens=1024, hbm_slot_dir=hbm_dir
    )
    sidecar_dir = DraftSwaSidecarDirectory(
        capacity=16, sliding_window=4096, logical_block_tokens=1024, root_blocks=12
    )
    k10 = make_offload_key(b"\x10" * 32, 0)
    k20 = make_offload_key(b"\x20" * 32, 0)
    k30 = make_offload_key(b"\x30" * 32, 0)

    class _FakeGPUSpec(GPULoadStoreSpec):
        def __init__(self, ids: list[int]) -> None:
            self.block_ids = np.array(ids, dtype=np.int64)

    class _FakeRaidenSpec(RaidenLoadStoreSpec):
        def __init__(self, keys: list) -> None:
            self.keys = keys

    base_meta = OffloadingConnectorMetadata(
        load_jobs={},
        store_jobs={
            1: SimpleNamespace(
                req_id="urgent_req",
                src_spec=_FakeGPUSpec([10, 20]),
                dst_spec=_FakeRaidenSpec([k10, k20]),
            ),
            2: SimpleNamespace(
                req_id="normal_req",
                src_spec=_FakeGPUSpec([10]),
                dst_spec=_FakeRaidenSpec([k30]),
            ),
        },
    )
    sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
    sched._raiden_manager = SimpleNamespace()
    sched._staged = SimpleNamespace()
    sched._write_back = None
    sched._wb_urgent = {"urgent_req"}
    sched._draft_sidecar_dir = sidecar_dir
    sched._draft_prefix_guard = guard
    sched._draft_store_acks = {}
    sched._step_draft_loads = {}
    sched._req_status = {
        "urgent_req": SimpleNamespace(
            req=SimpleNamespace(num_tokens=2048),
            group_states=[SimpleNamespace(offload_keys=[k10, k20])],
        ),
        "normal_req": SimpleNamespace(
            req=SimpleNamespace(num_tokens=1024),
            group_states=[SimpleNamespace(offload_keys=[k30])],
        ),
    }
    sched._has_store_chunk_range = lambda: False
    sched._build_staged_meta = lambda _m, _s, _u, reallocated=None: (
        RaidenOffloadingConnectorMetadata(load_jobs={}, store_jobs={})
    )
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler."
        "OffloadingConnectorScheduler.build_connector_meta",
        lambda _self, _out: base_meta,
    )
    out_meta = sched.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
        )
    )
    # Urgent store packs old_slot_10 ONLY and skips slotless victim 20!
    assert len(out_meta.draft_urgent_stores) == 1
    urgent_pairs = next(iter(out_meta.draft_urgent_stores.values()))
    assert [src for src, _ in urgent_pairs] == [old_slot_10]
    assert sidecar_dir.store_skipped_missing_draft == 1
    # Normal store packs new_slot_10!
    assert len(out_meta.draft_stores) == 1
    normal_pairs = next(iter(out_meta.draft_stores.values()))
    assert [src for src, _ in normal_pairs] == [new_slot_10]
    # LUT updates drained cleanly onto RaidenOffloadingConnectorMetadata.
    assert dict(out_meta.draft_hbm_slot_updates)[10] == new_slot_10
    assert dict(out_meta.draft_hbm_slot_updates)[20] == new_slot_20


def test_stage3_scheduler_respects_offload_transport_active_drain_gate(monkeypatch):
    hbm_dir = DraftHbmSlotDirectory(
        capacity=8, sliding_window=4096, logical_block_tokens=1024
    )
    guard = DraftSwaPrefixGuard(
        sliding_window=4096, logical_block_tokens=1024, hbm_slot_dir=hbm_dir
    )
    sched = TPURaidenConnectorScheduler.__new__(TPURaidenConnectorScheduler)
    sched.reqs_to_release = {}
    sched._stage3_draft_prefix_guard = guard
    sched._stage3_register_ahead_enabled = lambda: False
    monkeypatch.setattr(
        "vllm_torchtpu.distributed.kv_transfer.tpu_connector.TPUConnectorScheduler.build_connector_meta",
        lambda _self, _out: TPUConnectorMetadata(),
    )

    # When offload_transport_active=True, Stage-3 scheduler must NOT drain LUT deltas.
    hbm_dir.offload_transport_active = True
    hbm_dir.pin_request_window("r1", [7], window_start=0)
    meta_suppressed = sched.build_connector_meta(None)
    assert meta_suppressed.draft_hbm_slot_updates == []
    assert len(hbm_dir._pending_updates) == 1

    # When offload_transport_active=False, Stage-3 scheduler owns draining LUT deltas.
    hbm_dir.offload_transport_active = False
    meta_drained = sched.build_connector_meta(None)
    assert meta_drained.draft_hbm_slot_updates == [(7, 1)]
    assert hbm_dir._pending_updates == {}


def test_packed_staging_translation_error_returns_rows_and_mixed_layers_fail_closed(
    monkeypatch,
):
    from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging as ps

    monkeypatch.setattr(ps, "record_fence_event", lambda: object())
    monkeypatch.setattr(ps, "synchronize_tensors", lambda *_a, **_kw: None)
    rows = StagingRows(8)
    draft_rows = StagingRows(8)

    def _boom(_ids, _ctx):
        raise RuntimeError("missing draft slot")

    ctrl = PackedStage3StagingController(
        tag=TAG_MM3_PACKED,
        staging=SimpleNamespace(),
        rows=rows,
        draft_tag=TAG_MM3_DRAFT_PACKED,
        draft_staging=SimpleNamespace(),
        draft_rows=draft_rows,
        draft_sliding_window=4096,
        draft_block_translator=_boom,
    )
    ctrl.enqueue_sends(
        reqs_to_send={
            "req1": SendMeta(
                uuid=1,
                local_block_ids=[1, 2, 3, 4],
                expiration_time=9e9,
                num_tokens=4096,
            )
        },
        page_tokens=128,
        src_dcp_size=8,
        terminal_sends={},
        registered_sends={},
    )
    with pytest.raises(RuntimeError, match="missing draft slot"):
        ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=8,
            transfer_rank=0,
            transfer_parallelism=8,
            row_bytes=4096,
            draft_row_bytes=4096,
            register_one=lambda *_a: True,
        )
    # Both target and draft staging rows must be returned (zero leak).
    assert rows.num_free == 8
    assert draft_rows.num_free == 8

    # Mixed compact draft + target layers in _build_attention_metadata_for_layers
    # must fail closed instead of staging untranslated block tables.
    runner = SimpleNamespace(
        attn_groups=[],
        _attn_metadata_builder_ctx=SimpleNamespace(staged_block_tables=None),
    )
    TPUModelRunner.init_draft_hbm_slot_lut(
        runner,
        num_target_blocks=32,
        draft_num_blocks=9,
        draft_layer_names={"draft_0"},
    )
    with pytest.raises(RuntimeError, match="Mixed compact draft"):
        TPUModelRunner.build_attention_metadata_for_layers(
            runner, {"draft_0", "target_0"}, num_reqs_padded=2
        )


def test_stage3_producer_prompt_minus_one_boundary_and_decode_sliding_window():
    """Reproduces the exact prompt_tokens % 1024 == 1023 Stage-3 boundary
    (e.g. prompt=94207 -> SendMeta num_tokens=94206, first_swa(94207)=88 vs
    first_swa(94206)=87) across prefix lookup, chunked alloc, sidecar cap, and
    Stage-3 pack, plus Decode pin-window sliding across long outputs."""
    from vllm_torchtpu.offload.draft_swa import (
        DraftSwaSidecarDirectory,
        draft_swa_live_block_slice,
    )

    kv = _FakeKVCacheManager(num_blocks=200)
    # Offload attaches first (non-producer), then Stage-3 producer OR-merges flag.
    guard = attach_draft_swa_prefix_guard(
        kv, sliding_window=4096, logical_block_tokens=1024, hbm_slot_capacity=64
    )
    assert guard.is_stage3_producer is False
    guard2 = attach_draft_swa_prefix_guard(
        kv,
        sliding_window=4096,
        logical_block_tokens=1024,
        hbm_slot_capacity=64,
        is_stage3_producer=True,
    )
    assert guard2 is guard and guard.is_stage3_producer is True
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    # 1) Fresh chunked prefill on prompt=94207 (92 blocks: 0..91).
    req = _make_req("p-94207", num_prompt_tokens=94207)
    assert guard.effective_request_tokens(req) == 94206
    for chunk_start in range(0, 94207, 8192):
        step_tok = min(8192, 94207 - chunk_start)
        req.num_computed_tokens = chunk_start
        res = kv.allocate_slots(req, num_new_tokens=step_tok)
        assert res is not None
    blocks = [b.block_id for b in kv.get_blocks("p-94207").blocks[0]]
    assert len(blocks) == 92
    # Stage-3 sends num_tokens = 94206 -> first_swa = 87, blocks[87..91].
    first_swa, num_pages = draft_swa_live_block_slice(94206, 4096, 1024)
    assert (first_swa, num_pages) == (87, 92)
    for bid in blocks[first_swa:num_pages]:
        assert hbm_dir.get_slot(bid) > 0
        assert hbm_dir.is_pinned(bid)
    # Blocks strictly before 87 stay slotless.
    assert hbm_dir.get_slot(blocks[86]) == 0

    # 2) _p_side_truncated=True must NOT subtract 1 a second time.
    req_trunc = _make_req(
        "p-trunc",
        num_prompt_tokens=94207,
        kv_transfer_params={"_p_side_truncated": True},
    )
    assert guard.effective_request_tokens(req_trunc) == 94207

    # 3) Local HBM prefix hit up to block 88 where block 87 lacks a draft slot
    # must truncate before block 87 on a Stage-3 producer.
    kv.free(req)
    hbm_dir.release_blocks([blocks[87]])
    assert hbm_dir.get_slot(blocks[87]) == 0
    safe = guard.safe_local_prefix_tokens(
        blocks,
        num_tokens=guard.effective_request_tokens(req),
        matched_tokens=88 * 1024,
    )
    assert safe == 87 * 1024

    # 4) Offload sidecar cap with effective_request_tokens on prompt=94207
    # checks chunk 87 (does not treat chunk 87 as target-only).
    sidecar = DraftSwaSidecarDirectory(
        capacity=16, sliding_window=4096, logical_block_tokens=1024
    )
    fake_keys = [f"k-{i}" for i in range(88)]
    # Missing key for chunk 87 in sidecar must cap host hit at 87 chunks, not 88.
    capped = sidecar.cap_host_hit_chunks(
        prompt_tokens=guard.effective_request_tokens(req),
        local_chunks=0,
        candidate_host_chunks=88,
        keys=fake_keys,
    )
    assert capped == 87

    # 5) Decode consumer active-decode sliding window must advance past stale
    # kv_transfer_params["num_tokens"] as output grows across multiple blocks.
    kv_d = _FakeKVCacheManager(num_blocks=64)
    guard_d = attach_draft_swa_prefix_guard(
        kv_d,
        sliding_window=4096,
        logical_block_tokens=1024,
        hbm_slot_capacity=32,
        is_stage3_producer=False,
    )
    hbm_d = guard_d.hbm_slot_dir
    assert hbm_d is not None
    d_req = _make_req(
        "d-long",
        num_prompt_tokens=8192,
        num_tokens=8192,
        kv_transfer_params={"num_tokens": 8191},
    )
    # Stage-3 async load for 8191 tokens (first_swa=4 -> pins blocks 4..7).
    assert (
        kv_d.allocate_slots(d_req, num_new_tokens=0, num_external_computed_tokens=8191)
        is not None
    )
    d_blocks_init = [b.block_id for b in kv_d.get_blocks("d-long").blocks[0]]
    assert hbm_d.is_pinned(d_blocks_init[4])
    # First decode step (computed=8191 < prompt=8192): stays anchored to 8191.
    d_req.num_computed_tokens = 8191
    assert kv_d.allocate_slots(d_req, num_new_tokens=1) is not None
    assert hbm_d.is_pinned(d_blocks_init[4])
    # Advance decode well past prompt + 2 blocks (+2048 tokens) -> block 4 must unpin.
    d_req.num_computed_tokens = 10400
    d_req.num_tokens = 10408
    assert kv_d.allocate_slots(d_req, num_new_tokens=8) is not None
    assert not hbm_d.is_pinned(d_blocks_init[4])
    assert not hbm_d.is_pinned(d_blocks_init[5])
    assert hbm_d.is_pinned(kv_d.get_blocks("d-long").blocks[0][6].block_id)


class _CowFakeKVCacheManager(_FakeKVCacheManager):
    """Extends _FakeKVCacheManager to simulate FullAttentionManager CoW on
    sub-block partial local prefix hits."""

    def allocate_slots(
        self,
        request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks=None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids=(),
    ):
        cur = self.req_blocks.setdefault(request.request_id, [])
        partial = (
            new_computed_blocks is not None
            and not cur
            and num_new_computed_tokens % 1024 != 0
            and len(new_computed_blocks.blocks[0])
            == num_new_computed_tokens // 1024 + 1
        )
        if new_computed_blocks is not None and not cur:
            for b in new_computed_blocks.blocks[0]:
                b.ref_cnt += 1
                cur.append(b)
        fresh: list[_FakeBlock] = []
        if partial:
            cow_blk = self.block_pool.get_new_blocks(1)[0]
            cur[-1] = cow_blk
            fresh.append(cow_blk)
        total_tokens = (
            int(request.num_computed_tokens)
            + int(num_new_computed_tokens)
            + int(num_external_computed_tokens)
            + int(num_new_tokens)
            + int(num_lookahead_tokens)
        )
        need_blocks = max(0, (total_tokens + 1023) // 1024 - len(cur))
        extra = self.block_pool.get_new_blocks(need_blocks)
        cur.extend(extra)
        fresh.extend(extra)
        return _FakeBlocks(fresh)


def test_compact_draft_hbm_partial_hit_cow_alloc_and_source_pin():
    """Partial-hit CoW inside the active SWA window must:
    1. Count the CoW dst block in both needed_slots and n_alloc_blocks so
       can_satisfy_alloc fails closed at the exact 1-slot boundary.
    2. Pin the CoW src block's draft slot for the step so allocating dst with
       zero free slots cannot evict src even when src sits at the LRU head.
    3. Allocate a fresh draft slot for dst and clear dst from missing_block_ids.
    4. Leave a CoW block strictly before first_swa slotless without failing."""
    # Sub-test 1: exact 1-slot boundary on both needed_slots and n_alloc_blocks.
    # Capacity = 7 slots. Request A (5 blocks) + Request X (1 block) free ->
    # 1 free slot, 6 unpinned active slots (a[0..4], x[0]).
    # Request B (5,500 tokens, partial hit 4,608 inside a[4]): window is 1..5
    # (kept = a[1..4]), so unpinned_outside = 2 (a[0], x[0]).
    # CoW needs needed_slots = 2 (dst[4], blk[5]) and n_alloc_blocks = 2.
    # worst_case_available = 1 + max(0, 2 - 2) = 1 < 2 -> must refuse.
    # Reverting either n_alloc_blocks (+1) or needed_slots (alloc_start) would
    # falsely admit (1 + (2 - 1) = 2 >= 2, or 1 >= 1).
    kv = _CowFakeKVCacheManager(num_blocks=64)
    guard = attach_draft_swa_prefix_guard(
        kv,
        sliding_window=4096,
        logical_block_tokens=1024,
        hbm_slot_capacity=7,
        is_stage3_producer=True,
    )
    hbm_dir = guard.hbm_slot_dir
    assert hbm_dir is not None

    req_a = _make_req("a", num_prompt_tokens=4800)
    assert kv.allocate_slots(req_a, num_new_tokens=4800) is not None
    a_blocks = list(kv.get_blocks("a").blocks[0])
    assert len(a_blocks) == 5
    kv.free(req_a)

    req_x = _make_req("x", num_prompt_tokens=1024)
    assert kv.allocate_slots(req_x, num_new_tokens=1024) is not None
    kv.free(req_x)
    hbm_dir.take_slot_updates()

    recorded_alloc_checks: list[tuple[int, int]] = []
    orig_can_satisfy = hbm_dir.can_satisfy_alloc

    def spy_can_satisfy(*args, **kwargs):
        recorded_alloc_checks.append((kwargs["needed_slots"], kwargs["n_alloc_blocks"]))
        return orig_can_satisfy(*args, **kwargs)

    hbm_dir.can_satisfy_alloc = spy_can_satisfy
    req_b_tight = _make_req("b-tight", num_prompt_tokens=5500)
    assert (
        kv.allocate_slots(
            req_b_tight,
            num_new_tokens=5500 - 4608,
            num_new_computed_tokens=4608,
            new_computed_blocks=_FakeBlocks(a_blocks),
        )
        is None
    )
    assert recorded_alloc_checks == [(2, 2)]

    # Sub-test 2: zero free slots with src2_bid at the LRU head right when
    # cow_dst allocates via eviction. Capacity = 7 slots: A2 (5 blocks) + Y
    # (2 blocks) free -> 0 free slots, LRU order [a2[0..4], y[0], y[1]].
    # B2 (4,700 tokens, partial hit 4,608, window 0..4) pins a2[0..3] (moving
    # them to MRU), leaving a2[4] (CoW src) at the very front of the LRU queue.
    # pin_cow_source must protect a2[4] so eviction takes y[0] instead.
    kv2 = _CowFakeKVCacheManager(num_blocks=64)
    guard2 = attach_draft_swa_prefix_guard(
        kv2,
        sliding_window=4096,
        logical_block_tokens=1024,
        hbm_slot_capacity=7,
        is_stage3_producer=True,
    )
    hbm2 = guard2.hbm_slot_dir
    assert hbm2 is not None
    req_a2 = _make_req("a2", num_prompt_tokens=4800)
    assert kv2.allocate_slots(req_a2, num_new_tokens=4800) is not None
    a2_blocks = list(kv2.get_blocks("a2").blocks[0])
    src2_bid = a2_blocks[4].block_id
    src2_slot = hbm2.get_slot(src2_bid)
    kv2.free(req_a2)

    req_y = _make_req("y", num_prompt_tokens=2048)
    assert kv2.allocate_slots(req_y, num_new_tokens=2048) is not None
    y_blocks = list(kv2.get_blocks("y").blocks[0])
    y0_bid = y_blocks[0].block_id
    y0_slot = hbm2.get_slot(y0_bid)
    kv2.free(req_y)
    hbm2.take_slot_updates()
    assert hbm2.active_slots == 7

    # Mark the next fresh block missing to verify guarded_allocate_slots clears
    # missing_block_ids on the CoW destination block at index 4.
    next_cow_bid = kv2.block_pool.free_queue[0].block_id
    guard2.mark_draft_missing([next_cow_bid])

    req_b2 = _make_req("b2", num_prompt_tokens=4700)
    res_b2 = kv2.allocate_slots(
        req_b2,
        num_new_tokens=4700 - 4608,
        num_new_computed_tokens=4608,
        new_computed_blocks=_FakeBlocks(a2_blocks),
    )
    assert res_b2 is not None
    b2_blocks = list(kv2.get_blocks("b2").blocks[0])
    cow_dst_bid = b2_blocks[4].block_id
    assert cow_dst_bid == next_cow_bid
    assert cow_dst_bid != src2_bid
    # Missing flag cleared for CoW dst and recorded in reallocated_missing.
    assert cow_dst_bid not in guard2.missing_block_ids
    assert cow_dst_bid in guard2.reallocated_missing
    # One eviction occurred: y[0] was evicted instead of CoW src a2[4].
    assert hbm2.evictions == 1
    assert hbm2.get_slot(src2_bid) == src2_slot
    assert hbm2.is_pinned(src2_bid)
    assert hbm2.get_slot(y0_bid) == 0
    cow_dst_slot = hbm2.get_slot(cow_dst_bid)
    assert cow_dst_slot == y0_slot
    assert cow_dst_slot != src2_slot
    updates = dict(hbm2.take_slot_updates())
    assert updates.get(src2_bid) is None  # src slot never cleared in CoW step
    assert updates[y0_bid] == 0
    assert updates[cow_dst_bid] == cow_dst_slot
    # Step pin clears after take_slot_updates().
    assert not hbm2.is_pinned(src2_bid)

    # Sub-test 3: partial hit strictly before first_swa (4,608 hit on a 12k
    # prompt -> first_swa(11999)=7 > cow_idx=4). Src has no draft slot; CoW
    # succeeds and dst stays slotless.
    kv3 = _CowFakeKVCacheManager(num_blocks=64)
    guard3 = attach_draft_swa_prefix_guard(
        kv3,
        sliding_window=4096,
        logical_block_tokens=1024,
        hbm_slot_capacity=12,
        is_stage3_producer=True,
    )
    hbm3 = guard3.hbm_slot_dir
    assert hbm3 is not None
    req_short = _make_req("short", num_prompt_tokens=4800)
    assert kv3.allocate_slots(req_short, num_new_tokens=4800) is not None
    short_blocks = list(kv3.get_blocks("short").blocks[0])
    kv3.free(req_short)
    hbm3.release_blocks([short_blocks[4].block_id])
    hbm3.take_slot_updates()
    assert hbm3.get_slot(short_blocks[4].block_id) == 0

    req_long = _make_req("long", num_prompt_tokens=12000)
    res_long = kv3.allocate_slots(
        req_long,
        num_new_tokens=12000 - 4608,
        num_new_computed_tokens=4608,
        new_computed_blocks=_FakeBlocks(short_blocks),
    )
    assert res_long is not None
    long_blocks = list(kv3.get_blocks("long").blocks[0])
    assert long_blocks[4].block_id != short_blocks[4].block_id
    assert hbm3.get_slot(long_blocks[4].block_id) == 0
    for idx in range(7, 12):
        assert hbm3.get_slot(long_blocks[idx].block_id) > 0


def test_dense_kv_cow_copy_compact_draft_pools_and_connector_order(monkeypatch):
    """Verify dense KV CoW copies with M>0 compact draft pools:
    1. _dense_kv_copy_supported keys on kv_cache_config.cache_hit_alignment_tokens.
    2. Target pools copy by raw block IDs; compact draft pools (identified by
       draft_kv_caches even when num_blocks == draft_num_blocks) translate via
       LUT and stage all index H2D uploads in _unfenced_h2d_sources.
    3. Pairs with dst_slot == 0 (outside SWA window) skip draft copy; pairs with
       dst_slot > 0 and src_slot == 0 fail fast.
    4. With an active KV connector, _update_states defers dense CoW copies and
       maybe_setup_kv_connector flushes them right after handle_preemptions,
       bind_connector_metadata, and start_load_kv."""
    from vllm.v1.core.kv_cache_utils import KVCacheBlockCopy
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    import vllm_torchtpu
    import vllm_torchtpu.runner.tpu_runner as runner_mod
    from vllm_torchtpu.runner.min_tokens import MinTokensTracker

    monkeypatch.setattr(vllm_torchtpu, "_dcp_fine_prefix_match_unit", lambda *_: 128)

    def _make_runner(
        kv_caches, num_blocks, vllm_config=None, cache_hit_alignment_tokens=None
    ):
        r = object.__new__(TPUModelRunner)
        r.requests = {}
        r._mamba_state_pos = {}
        r._mamba_offset_seeded = set()
        r._pre_async_results = None
        r._min_tokens = MinTokensTracker()
        r._unified_kv_layout = False
        r.kv_cache_raw_tensors = []
        r._registered_h2d_sources = set()
        r._unfenced_h2d_sources = []
        r._install_spec_token_room_guard = lambda: None
        r.kv_cache_config = SimpleNamespace(
            num_blocks=num_blocks,
            has_mamba_layers=False,
            cache_hit_alignment_tokens=cache_hit_alignment_tokens,
        )
        r.vllm_config = vllm_config
        r.kv_caches = kv_caches
        r.device = "cpu"
        r._draft_hbm_num_blocks = None
        r._draft_hbm_layer_names = frozenset()
        r._draft_hbm_caches = ()
        r._draft_hbm_slot_lut = None
        r._pending_dense_kv_block_copies = None
        return r

    # 1. Consumer (1024-aligned) vs Producer / Offload (128-aligned) vs unset.
    for alignment, expected in ((1024, False), (128, True), (None, True)):
        r_gate = _make_runner(
            [torch.zeros(8, 4)],
            num_blocks=8,
            cache_hit_alignment_tokens=alignment,
        )
        assert TPUModelRunner._dense_kv_copy_supported(r_gate) is expected

    # 2. Target + Compact Draft pools copy with equal num_blocks == draft_num_blocks
    # to prove identity-based classification (not shape guesswork).
    num_blocks = 8
    target = torch.arange(num_blocks * 4, dtype=torch.float32).reshape(num_blocks, 4)
    draft = torch.arange(100, 100 + num_blocks * 3, dtype=torch.float32).reshape(
        num_blocks, 3
    )
    before_target, before_draft = target.clone(), draft.clone()
    r = _make_runner([target, draft], num_blocks=num_blocks)
    TPUModelRunner.init_draft_hbm_slot_lut(
        r,
        num_target_blocks=num_blocks,
        draft_num_blocks=num_blocks,
        draft_layer_names={"draft_0"},
        draft_kv_caches=[draft],
    )
    # Pair A (2 -> 5): inside SWA window (LUT 2->3, 5->6).
    # Pair B (1 -> 4): outside SWA window (LUT 1->0, 4->0) -> skip draft copy.
    TPUModelRunner.apply_draft_hbm_slot_updates(r, [(2, 3), (5, 6)])

    def _cpu_copy(pools, src, dst):
        for pool in pools:
            pool[dst.long()] = pool[src.long()]

    monkeypatch.setattr(runner_mod, "copy_pool_blocks", _cpu_copy)
    copies = [
        KVCacheBlockCopy(src_block_id=2, dst_block_id=5),
        KVCacheBlockCopy(src_block_id=1, dst_block_id=4),
    ]
    TPUModelRunner._apply_dense_kv_cache_block_copies(r, copies)
    # All 4 index uploads (target src/dst + draft src/dst) are H2D-staged.
    assert len(r._unfenced_h2d_sources) == 4
    torch.testing.assert_close(target[5], before_target[2])
    torch.testing.assert_close(target[4], before_target[1])
    torch.testing.assert_close(draft[6], before_draft[3])
    # Slot 0 and slot 4 remain untouched in the draft pool.
    torch.testing.assert_close(draft[0], before_draft[0])
    torch.testing.assert_close(draft[4], before_draft[4])

    # 3. Missing src draft slot for a live dst draft slot must fail fast.
    TPUModelRunner.apply_draft_hbm_slot_updates(r, [(2, 0)])
    with pytest.raises(RuntimeError, match="null draft slot 0"):
        TPUModelRunner._apply_dense_kv_cache_block_copies(
            r, [KVCacheBlockCopy(src_block_id=2, dst_block_id=5)]
        )

    # 4. Deferred ordering through real maybe_setup_kv_connector.
    events: list[str] = []
    monkeypatch.setattr(
        GPUModelRunner,
        "_update_states",
        lambda _self, _out: events.append("base"),
    )
    connector = SimpleNamespace(
        handle_preemptions=lambda _m: events.append("handle_preemptions"),
        bind_connector_metadata=lambda _m: events.append("bind_connector_metadata"),
        start_load_kv=lambda *_a, **_kw: events.append("start_load_kv"),
    )
    monkeypatch.setattr(runner_mod, "has_kv_transfer_group", lambda: True)
    monkeypatch.setattr(runner_mod, "get_kv_transfer_group", lambda: connector)
    r_defer = _make_runner([torch.zeros(8, 4)], num_blocks=8)
    r_defer._apply_dense_kv_cache_block_copies = lambda c: events.append(
        f"dense:{len(c)}"
    )
    sched_out = SchedulerOutput.make_empty()
    sched_out.kv_connector_metadata = object()
    sched_out.kv_cache_block_copies = [KVCacheBlockCopy(src_block_id=2, dst_block_id=5)]
    TPUModelRunner._update_states(r_defer, sched_out)
    assert events == ["base"]
    # Overwriting unflushed deferred copies fails loudly.
    with pytest.raises(AssertionError, match="not flushed"):
        TPUModelRunner._update_states(r_defer, sched_out)
    # Remove the extra "base" recorded before the assertion raised.
    events.pop()

    TPUModelRunner.maybe_setup_kv_connector(r_defer, sched_out)
    assert events == [
        "base",
        "handle_preemptions",
        "bind_connector_metadata",
        "start_load_kv",
        "dense:1",
    ]
    # A subsequent connector setup with no pending copies does not re-run dense.
    TPUModelRunner.maybe_setup_kv_connector(r_defer, sched_out)
    assert events == [
        "base",
        "handle_preemptions",
        "bind_connector_metadata",
        "start_load_kv",
        "dense:1",
        "handle_preemptions",
        "bind_connector_metadata",
        "start_load_kv",
    ]
