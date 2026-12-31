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
"""CPU unit tests for lossless sliding-window draft KV capping (DRAM + Stage-3)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_offload.base import make_offload_key

from tests.distributed.raiden_test_utils import (
    minimax_m3_named_kv_caches,
    minimax_m3_vllm_config,
)
from vllm_torchtpu.distributed.kv_transfer import tpu_connector as tc
from vllm_torchtpu.distributed.kv_transfer.raiden import packed_staging as ps
from vllm_torchtpu.distributed.kv_transfer.raiden.layout_fingerprint import (
    MINIMAX_M3_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
    MINIMAX_M3_SPLIT_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
    measured_minimax_m3_layout_fingerprint,
    measured_packed_staging_layout_fingerprint,
    measured_split_packed_staging_layout_fingerprint,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
    PackedStage3StagingController,
    packed_staging_hbm_reserve_from_leaves,
)
from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
    TAG_MM3_DRAFT,
    TAG_MM3_DRAFT_PACKED,
    TAG_MM3_IDX,
    TAG_MM3_KV,
    TAG_MM3_PACKED,
    TAG_MM3_SCALE,
    build_minimax_m3_pool_manifest,
    build_multi_packed_pool_manifest,
    build_packed_pool_manifest,
)
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
    TPURaidenConnectorWorker,
    _Stage3LoadMeta,
    pd_draft_kv_swa_cap,
    pd_draft_staging_rows,
    pd_staging_hbm_reserve_bytes,
)
from vllm_torchtpu.offload.draft_swa import (
    DRAFT_OFFLOAD_STAGING_BUFFERS,
    DRAFT_OFFLOAD_STAGING_ROWS,
    DraftSwaSidecarDirectory,
    DraftSwaWorkerSidecar,
    attach_draft_swa_prefix_guard,
    compute_draft_sidecar_capacity,
    draft_swa_live_block_slice,
    draft_swa_max_tail_blocks,
    draft_swa_stage3_transfer_plan,
    draft_swa_window_from_kv_cache_config,
    parse_draft_kv_swa_cap,
)
from vllm_torchtpu.offload.raiden_staging import (
    STAGING_LANES,
    StagingBuffer,
    StagingRows,
    layout_from_tensors,
    padded_row_bytes,
    staging_hbm_reserve_bytes,
)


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


def _key(n: int) -> object:
    return make_offload_key(b"blk_%04d" % n, 0)


def _minimax_unified_kv_cache_config(
    *,
    num_blocks: int = 32,
    block_size: int = 128,
    sliding_window: int = 4096,
) -> KVCacheConfig:
    mla = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.uint8,
    )
    draft = FullAttentionSpec(
        block_size=block_size,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        sliding_window=sliding_window,
    )
    leaves = {
        "model.layers.0.self_attn": mla,
        "model.layers.1.self_attn": mla,
        "draft.layers.0.self_attn": draft,
    }
    group_spec = UniformTypeKVCacheSpecs(
        block_size=block_size,
        kv_cache_specs=leaves,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(list(leaves), group_spec)],
    )


def _fill_random_minimax_caches(caches: dict[str, torch.Tensor], seed: int) -> None:
    rng = np.random.default_rng(seed)
    for tensor in caches.values():
        if tensor.dtype == torch.uint8:
            tensor.copy_(
                torch.from_numpy(
                    rng.integers(0, 255, size=tensor.shape, dtype=np.uint8)
                )
            )
        elif tensor.dtype == torch.float32:
            tensor.copy_(
                torch.from_numpy(rng.standard_normal(tensor.shape).astype(np.float32))
            )
        elif tensor.dtype == torch.float8_e4m3fn:
            # Keep bit patterns finite (avoid 0x7f/0xff NaN sentinel).
            raw = rng.integers(0, 120, size=tensor.shape, dtype=np.uint8)
            tensor.copy_(torch.from_numpy(raw).view(torch.float8_e4m3fn))


def _fill_garbage_minimax_caches(caches: dict[str, torch.Tensor]) -> None:
    for tensor in caches.values():
        if tensor.dtype == torch.uint8:
            tensor.fill_(0xAA)
        elif tensor.dtype == torch.float32:
            tensor.fill_(float("nan"))
        elif tensor.dtype == torch.float8_e4m3fn:
            tensor.view(torch.uint8).fill_(0x7F)


class TestDraftSwaBoundaryMath:
    @pytest.mark.parametrize(
        ("num_tokens", "expected_first", "expected_pages"),
        [
            (1, 0, 1),
            (128, 0, 1),
            (1024, 0, 1),
            (1025, 0, 2),
            (4095, 0, 4),
            (4096, 0, 4),
            (4097, 0, 5),
            (5118, 0, 5),
            (5119, 1, 5),
            (5120, 1, 5),
            (5121, 1, 6),
            (10240, 6, 10),
            (20000, 15, 20),
            (20480, 16, 20),
            (131071, 124, 128),
            (131072, 124, 128),
            (131073, 124, 129),
        ],
    )
    def test_exact_minimax_dcp8_boundaries(
        self, num_tokens: int, expected_first: int, expected_pages: int
    ):
        first, pages = draft_swa_live_block_slice(
            num_tokens, sliding_window=4096, logical_block_tokens=1024
        )
        assert (first, pages) == (expected_first, expected_pages)
        assert 1 <= pages - first <= draft_swa_max_tail_blocks(4096, 1024) == 5

        # Cross-check against the real cp_draft_attention._window_pages kernel
        # helper for every rank: first_swa must be <= every rank's first_page.
        import jax.numpy as jnp

        from vllm_torchtpu.layers.adapter.cp_draft_attention import _window_pages

        page_size = 128
        dcp = 8
        q_len = 16
        seq_lens = jnp.asarray([num_tokens + q_len], dtype=jnp.int32)
        cu_q_lens = jnp.asarray([0, q_len], dtype=jnp.int32)
        block_tables = jnp.arange(max(pages, 1), dtype=jnp.int32)[None, :]
        min_rank_first_page = pages
        for head_ranks in (1, 2):
            for rank in range(dcp):
                _, cache_lens, logical_blocks, _ = _window_pages(
                    seq_lens=seq_lens,
                    block_tables=block_tables,
                    cu_q_lens=cu_q_lens,
                    max_query_len=q_len,
                    sliding_window=4096,
                    page_size=page_size,
                    dcp=dcp,
                    head_ranks=head_ranks,
                    rank=rank,
                )
                assert int(cache_lens[0]) == num_tokens
                holder = rank % head_ranks
                rank_first_page = int((logical_blocks[0, 0] - holder) // dcp)
                assert first <= rank_first_page
                min_rank_first_page = min(min_rank_first_page, rank_first_page)
        assert first == min(min_rank_first_page, pages - 1)

    def test_exhaustive_tail_bound_never_exceeds_five(self):
        max_tail = draft_swa_max_tail_blocks(4096, 1024)
        assert max_tail == 5
        for num_tokens in range(1, 16385, 17):
            first, pages = draft_swa_live_block_slice(num_tokens, 4096, 1024)
            assert 0 <= first < pages
            assert pages - first <= max_tail
            # Every token p in [max(L - 4095, 0), L) lies inside [first * B, pages * B).
            first_seen = max(num_tokens - 4095, 0)
            assert first * 1024 <= first_seen
            assert pages * 1024 >= num_tokens

    def test_stage3_transfer_plan_all_skip_regimes(self):
        # No prefix skip on 20k prompt: 15 target-only blocks, 5 tail draft blocks.
        p0 = draft_swa_stage3_transfer_plan(
            num_tokens=20000,
            skip_tokens=0,
            sliding_window=4096,
            logical_block_tokens=1024,
        )
        assert (p0.num_pages, p0.prefix_pages, p0.first_swa_block) == (20, 0, 15)
        assert (p0.draft_local_offset, p0.draft_block_count, p0.draft_skip_pages) == (
            15,
            5,
            0,
        )
        assert p0.target_only_local_count == 15

        # Prefix hit below first_swa (10 < 15): 5 target-only + 5 draft blocks.
        p1 = draft_swa_stage3_transfer_plan(
            num_tokens=20000,
            skip_tokens=10 * 1024,
            sliding_window=4096,
            logical_block_tokens=1024,
        )
        assert (p1.draft_local_offset, p1.draft_block_count, p1.draft_skip_pages) == (
            5,
            5,
            0,
        )
        assert p1.target_only_local_count == 5

        # Prefix hit exactly at first_swa (15 == 15): 0 target-only, all 5 draft blocks.
        p2 = draft_swa_stage3_transfer_plan(
            num_tokens=20000,
            skip_tokens=15 * 1024,
            sliding_window=4096,
            logical_block_tokens=1024,
        )
        assert (p2.draft_local_offset, p2.draft_block_count, p2.draft_skip_pages) == (
            0,
            5,
            0,
        )
        assert p2.target_only_local_count == 0

        # Prefix hit inside SWA tail (18 > 15): 0 target-only, skip 3 draft, pull 2.
        p3 = draft_swa_stage3_transfer_plan(
            num_tokens=20000,
            skip_tokens=18 * 1024,
            sliding_window=4096,
            logical_block_tokens=1024,
        )
        assert (p3.draft_local_offset, p3.draft_block_count, p3.draft_skip_pages) == (
            0,
            2,
            3,
        )
        assert p3.target_only_local_count == 0

        with pytest.raises(ValueError, match="align"):
            draft_swa_stage3_transfer_plan(
                num_tokens=20000,
                skip_tokens=512,
                sliding_window=4096,
                logical_block_tokens=1024,
            )

    def test_config_parsing_and_host_dram_budget_partition(self, monkeypatch):
        monkeypatch.delenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", raising=False)
        assert not parse_draft_kv_swa_cap({})
        assert parse_draft_kv_swa_cap({"draft_kv_swa_cap": True})
        monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "1")
        assert parse_draft_kv_swa_cap({})
        assert not parse_draft_kv_swa_cap({"draft_kv_swa_cap": False})
        with pytest.raises(ValueError, match="draft_kv_swa_cap"):
            parse_draft_kv_swa_cap({"draft_kv_swa_cap": "maybe"})

        # Exact MiniMax-M3.1-Flash 8-rank byte geometry under a 680 GB DRAM pool.
        target_bytes = 4_700_160 * 8
        draft_bytes = 655_360 * 8
        full_bytes = target_bytes + draft_bytes
        total_host_bytes = 680_000_000_000
        baseline_blocks = total_host_bytes // full_bytes
        target_blocks, sidecar_blocks = compute_draft_sidecar_capacity(
            total_host_bytes=total_host_bytes,
            target_bytes_per_block=target_bytes,
            draft_bytes_per_block=draft_bytes,
            sliding_window=4096,
            logical_block_tokens=1024,
        )
        assert (
            target_blocks * target_bytes + sidecar_blocks * draft_bytes
            <= total_host_bytes
        )
        assert target_blocks > baseline_blocks
        # Net DRAM capacity increase exceeds +11% while holding >3,000 draft tail slots.
        assert (target_blocks - baseline_blocks) / baseline_blocks > 0.11
        assert sidecar_blocks >= 3000

        cfg = _minimax_unified_kv_cache_config(sliding_window=4096)
        assert draft_swa_window_from_kv_cache_config(cfg) == 4096


class TestOffloadDraftSidecarAndBranchSafety:
    def test_sidecar_branch_safety_cap_and_root_preservation(self):
        directory = DraftSwaSidecarDirectory(
            capacity=32,
            sliding_window=4096,
            logical_block_tokens=1024,
            root_blocks=2,
        )
        # Request A: 20 blocks (20,480 tokens), first_swa = 16, root = [0, 2).
        req_a_keys = [_key(i) for i in range(20)]
        req_a_blocks = list(range(100, 120))
        entries = directory.select_store_entries(
            req_keys=req_a_keys,
            req_num_tokens=20480,
            store_keys=req_a_keys,
            store_blocks=req_a_blocks,
            missing_block_ids=set(),
        )
        # Must save ONLY root blocks [0, 1] and tail blocks [16, 17, 18, 19].
        assert [k for k, _ in entries] == [
            _key(0),
            _key(1),
            _key(16),
            _key(17),
            _key(18),
            _key(19),
        ]
        reserved = directory.reserve_store_batch(entries)
        assert reserved is not None
        batch_id, _ = reserved
        # Uncommitted batch must NOT be visible as ready yet.
        assert not directory.has_ready(_key(16))
        directory.commit_store_batch(batch_id)
        for idx in (0, 1, 16, 17, 18, 19):
            assert directory.has_ready(_key(idx))
        for idx in range(2, 16):
            assert not directory.has_ready(_key(idx))

        # 1. Exact/extending hit on Request A2 (L=20,480, 19 host chunks):
        #    active window [16, 19) is 100% ready -> ZERO recompute!
        assert (
            directory.cap_host_hit_chunks(
                prompt_tokens=20480,
                local_chunks=0,
                candidate_host_chunks=19,
                keys=req_a_keys[:19],
            )
            == 19
        )

        # 2. Shorter forked Request B (L=10,240, first_swa=6) hitting blocks 0..8:
        #    blocks 6..8 lack draft KV -> MUST cap at 6 (dropping 6..8 so Prefill
        #    recomputes [6144, 10240), covering 100% of [L-4095, L)).
        capped_b = directory.cap_host_hit_chunks(
            prompt_tokens=10240,
            local_chunks=0,
            candidate_host_chunks=9,
            keys=req_a_keys[:9],
        )
        assert capped_b == 6
        assert directory.branch_caps == 1
        assert directory.branch_capped_chunks == 3

        # 3. Shorter forked Request C (L=2,048, first_swa=0) hitting root blocks 0..1:
        #    root blocks ARE in the sidecar -> full hit, ZERO recompute.
        assert (
            directory.cap_host_hit_chunks(
                prompt_tokens=2048,
                local_chunks=0,
                candidate_host_chunks=2,
                keys=req_a_keys[:2],
            )
            == 2
        )

        # 4. Much longer Request D (L=30,720, first_swa=26) hitting 0..19:
        #    20 <= first_swa(30720) = 26 -> Prefill recomputes the entire 4096 window,
        #    so ZERO draft KV is needed and all 20 target chunks are kept!
        assert (
            directory.cap_host_hit_chunks(
                prompt_tokens=30720,
                local_chunks=0,
                candidate_host_chunks=20,
                keys=req_a_keys[:20],
            )
            == 20
        )

        # 5. Poison-prevention: blocks in missing_block_ids must NEVER be saved.
        entries_missing = directory.select_store_entries(
            req_keys=req_a_keys,
            req_num_tokens=20480,
            store_keys=[_key(0), _key(16), _key(17)],
            store_blocks=[100, 116, 117],
            missing_block_ids={100, 116},
        )
        # _key(17) is already ready -> LRU touch only; 100 and 116 skipped as missing.
        assert entries_missing == []
        assert directory.store_skipped_missing_draft == 2

        # 6. Eviction race fails closed: prepare_load returns None if tail key absent.
        assert (
            directory.prepare_load(
                load_id=99,
                keys=req_a_keys[:9],
                device_block_ids=list(range(200, 209)),
                prompt_tokens=10240,
                local_chunks=0,
            )
            is None
        )

        # 7. Prefill +1 generated token clamp: prompt=20,478 (19 full chunks 0..18)
        #    with req_num_tokens=20,479 must still preserve chunk 15 so an exact
        #    replay at L=20,478 (first_swa=15) gets a full uncapped hit.
        dir_replay = DraftSwaSidecarDirectory(
            capacity=16, sliding_window=4096, logical_block_tokens=1024, root_blocks=0
        )
        replay_keys = [_key(200 + i) for i in range(19)]
        replay_entries = dir_replay.select_store_entries(
            req_keys=replay_keys,
            req_num_tokens=20479,
            store_keys=replay_keys,
            store_blocks=list(range(300, 319)),
            missing_block_ids=set(),
        )
        assert [k for k, _ in replay_entries] == [
            _key(215),
            _key(216),
            _key(217),
            _key(218),
        ]

    def test_worker_sidecar_bit_exact_fp8_roundtrip_and_hbm_reserve(self):
        src_caches = minimax_m3_named_kv_caches(
            num_blocks=24, num_layers=2, num_draft_layers=2
        )
        dst_caches = minimax_m3_named_kv_caches(
            num_blocks=24, num_layers=2, num_draft_layers=2
        )
        _fill_random_minimax_caches(src_caches, seed=7)
        _fill_garbage_minimax_caches(dst_caches)

        src_draft_pools = [t for t in src_caches.values() if t.ndim == 5]
        dst_draft_pools = [t for t in dst_caches.values() if t.ndim == 5]
        assert len(src_draft_pools) == 2

        worker_sidecar = DraftSwaWorkerSidecar(
            src_draft_pools,
            num_blocks=24,
            capacity=16,
            staging_rows=8,
            programs=_make_cpu_jax_programs,
        )
        worker_sidecar.precompile()

        # Store tail blocks [15, 16, 17, 18, 19] into host slots [3, 7, 1, 12, 5].
        store_pairs = [(15, 3), (16, 7), (17, 1), (18, 12), (19, 5)]
        done = worker_sidecar.store_batch(batch_id=1, pairs=store_pairs)
        assert done == [1]

        # Restore into dst_draft_pools at non-contiguous blocks [20, 4, 21, 9, 22].
        dst_sidecar = DraftSwaWorkerSidecar(
            dst_draft_pools,
            num_blocks=24,
            capacity=16,
            staging_rows=8,
            programs=_make_cpu_jax_programs,
        )
        dst_sidecar.host_pool.copy_(worker_sidecar.host_pool)
        load_pairs = [(3, 20), (7, 4), (1, 21), (12, 9), (5, 22)]
        dst_sidecar.load_and_unpack(load_pairs)

        for src_p, dst_p in zip(src_draft_pools, dst_draft_pools, strict=True):
            for (src_b, _), (_, dst_b) in zip(store_pairs, load_pairs, strict=True):
                assert torch.equal(
                    src_p[src_b].view(torch.uint8), dst_p[dst_b].view(torch.uint8)
                )

        # Verify staging_hbm_reserve_bytes accounts for target + 2x draft staging.
        kv_cfg = _minimax_unified_kv_cache_config(num_blocks=24)
        leaves = kv_cfg.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
        vllm_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="TPURaidenOffloadingConnector",
                kv_connector_extra_config={
                    "staging_blocks": 64,
                    "draft_kv_swa_cap": True,
                },
            )
        )
        target_payload = sum(
            s.page_size_bytes for k, s in leaves.items() if "draft" not in k
        )
        draft_payload = sum(
            s.page_size_bytes for k, s in leaves.items() if "draft" in k
        )
        expected_reserve = (
            64 * padded_row_bytes(target_payload)
            + 2
            * DRAFT_OFFLOAD_STAGING_BUFFERS
            * DRAFT_OFFLOAD_STAGING_ROWS
            * padded_row_bytes(draft_payload)
        )
        assert staging_hbm_reserve_bytes(vllm_cfg, leaves) == expected_reserve
        assert (
            worker_sidecar.hbm_bytes
            == 2 * DRAFT_OFFLOAD_STAGING_BUFFERS * 8 * worker_sidecar.row_bytes
        )


class _FakeKVCacheManager:
    """Minimal vLLM 0.32.0-signature KVCacheManager stand-in."""

    def __init__(self, block_size: int = 1024):
        self.block_size = block_size
        self.cached_blocks: list[SimpleNamespace] = []
        self.req_blocks: dict[str, SimpleNamespace] = {}
        self.next_reuse_block_ids: list[int] | None = None
        self._next_bid = 500

    def get_computed_blocks(self, request):
        limit = request.num_tokens - 1
        n = min(len(self.cached_blocks), limit // self.block_size)
        blocks = SimpleNamespace(blocks=(list(self.cached_blocks[:n]),))
        return blocks, n * self.block_size, n * self.block_size

    def get_computed_blocks_for_connector(self, request):
        blocks, n_toks, boundary = self.get_computed_blocks(request)
        return blocks, n_toks, boundary, False

    def truncate_computed_blocks(self, blocks, num_computed_tokens: int):
        assert num_computed_tokens % self.block_size == 0
        n = num_computed_tokens // self.block_size
        return SimpleNamespace(blocks=(list(blocks.blocks[0][:n]),))

    def get_blocks(self, req_id: str):
        return self.req_blocks.get(req_id)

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
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ):
        del (
            num_lookahead_tokens,
            delay_cache_blocks,
            num_encoder_tokens,
            full_sequence_must_fit,
            reserved_blocks,
            has_scheduled_reqs,
            skip_zeroing_group_ids,
        )
        reuse_block_ids = self.next_reuse_block_ids
        self.next_reuse_block_ids = None
        existing = self.req_blocks.get(request.request_id)
        if existing is None:
            adopted = (
                list(new_computed_blocks.blocks[0])
                if new_computed_blocks is not None
                else []
            )
            total_needed = (
                num_new_computed_tokens
                + num_external_computed_tokens
                + num_new_tokens
                + self.block_size
                - 1
            ) // self.block_size
            fresh_count = max(0, total_needed - len(adopted))
            if reuse_block_ids is not None:
                fresh = [
                    SimpleNamespace(block_id=b) for b in reuse_block_ids[:fresh_count]
                ]
            else:
                fresh = []
                for _ in range(fresh_count):
                    fresh.append(SimpleNamespace(block_id=self._next_bid))
                    self._next_bid += 1
            self.req_blocks[request.request_id] = SimpleNamespace(
                blocks=(adopted + fresh,)
            )
            return SimpleNamespace(blocks=(fresh,))
        else:
            extra = (num_new_tokens + self.block_size - 1) // self.block_size
            fresh = []
            for _ in range(extra):
                fresh.append(SimpleNamespace(block_id=self._next_bid))
                self._next_bid += 1
            self.req_blocks[request.request_id] = SimpleNamespace(
                blocks=(list(existing.blocks[0]) + fresh,)
            )
            return SimpleNamespace(blocks=(fresh,))


class TestDraftSwaLocalPrefixGuard:
    def test_truncates_shorter_sibling_and_preserves_valid_and_clears_on_realloc(self):
        mgr = _FakeKVCacheManager(block_size=1024)
        mgr.cached_blocks = [SimpleNamespace(block_id=10 + i) for i in range(20)]
        guard = attach_draft_swa_prefix_guard(
            mgr, sliding_window=4096, logical_block_tokens=1024
        )
        # Idempotent reuse on the same KVCacheManager instance.
        assert (
            attach_draft_swa_prefix_guard(
                mgr, sliding_window=4096, logical_block_tokens=1024
            )
            is guard
        )

        # Request A loaded blocks 10..25 (logical 0..15) target-only, 26..29 with draft.
        guard.mark_draft_missing(list(range(10, 26)))
        mgr.req_blocks["req_a"] = SimpleNamespace(
            blocks=([SimpleNamespace(block_id=10 + i) for i in range(20)],)
        )

        # Shorter sibling Request B (L=10,240, first_swa=6): originally hits 0..8
        # (9,216 tokens), where blocks 6..8 (ids 16..18) lack draft KV -> MUST truncate
        # to 6 blocks (6,144 tokens) so Prefill recomputes 6..9.
        req_b = SimpleNamespace(
            request_id="req_b", num_tokens=10240, kv_transfer_params=None
        )
        blocks_b, tok_b, boundary_b = mgr.get_computed_blocks(req_b)
        assert tok_b == 6 * 1024
        assert boundary_b == 6 * 1024
        assert [b.block_id for b in blocks_b.blocks[0]] == list(range(10, 16))
        assert guard.truncations == 1
        assert guard.truncated_blocks == 3

        # Same check through get_computed_blocks_for_connector (strict 1-arg
        # vLLM 0.32.0 signature, delegating to self.get_computed_blocks without
        # double-truncating or double-counting).
        req_b_dec = SimpleNamespace(
            request_id="req_b_dec",
            num_tokens=10240,
            kv_transfer_params={"num_tokens": 10239},
        )
        blocks_d, tok_d, _, _ = mgr.get_computed_blocks_for_connector(req_b_dec)
        assert tok_d == 6 * 1024
        assert len(blocks_d.blocks[0]) == 6
        assert guard.truncations == 2
        assert guard.truncated_blocks == 6

        # Longer sibling Request C (L=20,480, first_swa=16): blocks 16..18 (ids 26..28)
        # HAVE valid draft KV -> FULL 19-block hit, zero truncation!
        req_c = SimpleNamespace(
            request_id="req_c", num_tokens=20480, kv_transfer_params=None
        )
        blocks_c, tok_c, _ = mgr.get_computed_blocks(req_c)
        assert tok_c == 19 * 1024
        assert len(blocks_c.blocks[0]) == 19

        # Running Request A grows by 1 decode block: must NOT clear its existing
        # missing blocks 10..25!
        req_a = SimpleNamespace(
            request_id="req_a", num_tokens=20481, kv_transfer_params=None
        )
        mgr.allocate_slots(req_a, num_new_tokens=1)
        for bid in range(10, 26):
            assert bid in guard.missing_block_ids

        # Reallocating evicted block 16 for a brand new computed Request E clears 16!
        req_e = SimpleNamespace(
            request_id="req_e", num_tokens=1024, kv_transfer_params=None
        )
        mgr.next_reuse_block_ids = [16]
        mgr.allocate_slots(req_e, num_new_tokens=1024)
        assert 16 not in guard.missing_block_ids
        assert 17 in guard.missing_block_ids


class TestStage3DraftSwaCapping:
    def test_split_packed_producer_to_consumer_bit_exact_and_row_lifecycle(
        self, monkeypatch
    ):
        src_caches = minimax_m3_named_kv_caches(
            num_blocks=24, num_layers=2, num_draft_layers=2
        )
        dst_caches = minimax_m3_named_kv_caches(
            num_blocks=24, num_layers=2, num_draft_layers=2
        )
        _fill_random_minimax_caches(src_caches, seed=42)
        _fill_garbage_minimax_caches(dst_caches)

        raw_src = build_minimax_m3_pool_manifest(
            named_kv_caches=src_caches, raw_tensors=(), block_size_tokens=128
        )
        raw_dst = build_minimax_m3_pool_manifest(
            named_kv_caches=dst_caches, raw_tensors=(), block_size_tokens=128
        )
        src_target = [
            raw_src.storages[p.storage_index]
            for p in raw_src.pools
            if p.tag != TAG_MM3_DRAFT
        ]
        src_draft = [
            raw_src.storages[p.storage_index]
            for p in raw_src.pools
            if p.tag == TAG_MM3_DRAFT
        ]
        dst_target = [
            raw_dst.storages[p.storage_index]
            for p in raw_dst.pools
            if p.tag != TAG_MM3_DRAFT
        ]
        dst_draft = [
            raw_dst.storages[p.storage_index]
            for p in raw_dst.pools
            if p.tag == TAG_MM3_DRAFT
        ]

        src_t_buf = StagingBuffer(
            src_target,
            num_blocks=24,
            rows=24,
            device=torch.device("cpu"),
            programs=_make_cpu_jax_programs,
        )
        src_d_buf = StagingBuffer(
            src_draft,
            num_blocks=24,
            rows=8,
            device=torch.device("cpu"),
            programs=_make_cpu_jax_programs,
        )
        dst_t_buf = StagingBuffer(
            dst_target,
            num_blocks=24,
            rows=24,
            device=torch.device("cpu"),
            programs=_make_cpu_jax_programs,
        )
        dst_d_buf = StagingBuffer(
            dst_draft,
            num_blocks=24,
            rows=8,
            device=torch.device("cpu"),
            programs=_make_cpu_jax_programs,
        )

        monkeypatch.setattr(ps, "synchronize_tensors", lambda _t, wait=True: None)
        monkeypatch.setattr(ps, "record_fence_event", lambda: "ev")
        monkeypatch.setattr(ps, "event_is_retired", lambda _ev: True)

        prod_ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=src_t_buf,
            rows=StagingRows(24),
            chunk_max=8,
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=src_d_buf,
            draft_rows=StagingRows(8),
            draft_sliding_window=4096,
        )
        cons_ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=dst_t_buf,
            rows=StagingRows(24),
            chunk_max=8,
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=dst_d_buf,
            draft_rows=StagingRows(8),
            draft_sliding_window=4096,
        )

        # 20,000 tokens -> 20 target blocks [0..19], 5 live draft blocks [15..19].
        src_blocks = list(range(20))
        send_meta = SimpleNamespace(
            uuid=101,
            local_block_ids=src_blocks,
            num_tokens=20000,
            expiration_time=9e9,
        )
        prod_ctrl.enqueue_sends(
            reqs_to_send={"req1": send_meta},
            page_tokens=128,
            src_dcp_size=8,
            terminal_sends={},
            registered_sends={},
        )
        captured_spans = []

        def _register_one(req_id, _meta, _sched, _rows, spans):
            captured_spans.extend(spans)
            return True

        prod_ctrl.drain_pending_sends(
            page_tokens=128,
            src_dcp_size=8,
            transfer_rank=0,
            transfer_parallelism=8,
            row_bytes=src_t_buf.row_bytes,
            draft_row_bytes=src_d_buf.row_bytes,
            register_one=_register_one,
        )
        assert [s.tag for s in captured_spans] == [TAG_MM3_PACKED, TAG_MM3_DRAFT_PACKED]
        assert len(captured_spans[0].spans) == 20
        assert len(captured_spans[1].spans) == 5
        assert captured_spans[0].declared_bytes == 20 * src_t_buf.row_bytes
        assert captured_spans[1].declared_bytes == 5 * src_d_buf.row_bytes
        assert prod_ctrl.rows.num_free == 4
        assert prod_ctrl.draft_rows is not None and prod_ctrl.draft_rows.num_free == 3

        # Consumer enqueues & dispatches load for all 20 blocks (skip_tokens=0).
        dst_blocks = list(range(23, 3, -1))
        load_meta = _Stage3LoadMeta(
            uuid=101,
            source_req_id="req1",
            local_block_ids=dst_blocks,
            num_tokens=20000,
            src_controller_address="127.0.0.1:9999",
            src_job_name="p",
            src_engine_id="0",
            src_data_replica_idx=0,
            src_parallelism=8,
            skip_tokens=0,
        )
        assert cons_ctrl.enqueue_load(
            req_id="dst_req1",
            req_meta=load_meta,
            local_blocks=dst_blocks,
            synchronous=False,
            logical_block_tokens=1024,
        )
        dispatched: list[tuple[str, list[int]]] = []
        cons_ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids={"dst_req1": dst_blocks},
            reclaim_delay_s=60.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda rid, _m, rows, _s: dispatched.append((rid, rows)),
            logical_block_tokens=1024,
        )
        assert len(dispatched) == 1
        dst_t_rows = cons_ctrl.recv_rows["dst_req1"]
        dst_d_rows = cons_ctrl.draft_recv_rows["dst_req1"]
        assert len(dst_t_rows) == 20
        assert len(dst_d_rows) == 5
        assert cons_ctrl.draft_local_offsets["dst_req1"] == 15

        # Simulate wire transfer of target (20 rows) + draft (5 rows).
        src_t_rows = prod_ctrl.send_rows["req1"]
        src_d_rows = prod_ctrl.draft_send_rows["req1"]
        for sr, dr in zip(src_t_rows, dst_t_rows, strict=True):
            dst_t_buf.tensor[dr].copy_(src_t_buf.tensor[sr])
        for sr, dr in zip(src_d_rows, dst_d_rows, strict=True):
            dst_d_buf.tensor[dr].copy_(src_d_buf.tensor[sr])

        cons_ctrl.handle_transfer_outcomes(
            done_recving=["dst_req1"],
            failed_recving=[],
            expired_uncertain=set(),
            finished_loads_pending_cleanup=set(),
            load_block_ids={"dst_req1": dst_blocks},
        )

        # Target caches MUST be bit-exact on ALL 20 blocks [0..19].
        for s_pool, d_pool in zip(src_target, dst_target, strict=True):
            for sb, db in zip(src_blocks, dst_blocks, strict=True):
                assert torch.equal(
                    s_pool[sb].view(torch.uint8), d_pool[db].view(torch.uint8)
                )
        # Draft caches MUST be bit-exact on ALL 5 live tail blocks [15..19].
        for s_pool, d_pool in zip(src_draft, dst_draft, strict=True):
            for sb, db in zip(src_blocks[15:], dst_blocks[15:], strict=True):
                assert torch.equal(
                    s_pool[sb].view(torch.uint8), d_pool[db].view(torch.uint8)
                )
            # Earlier blocks [0..14] were NOT touched by wire transfer (still sentinel).
            for db in dst_blocks[:15]:
                assert bool((d_pool[db].view(torch.uint8) == 0x7F).all())

        # Both producer and consumer release BOTH target and draft rows cleanly.
        prod_ctrl.release_send_rows("req1")
        assert prod_ctrl.rows.num_free == 24
        assert prod_ctrl.draft_rows.num_free == 8
        cons_ctrl.sync_consumer_retirements(
            tp_group=None, tp_rank=0, reclaim_delay_s=60.0
        )
        assert cons_ctrl.rows.num_free == 24
        assert cons_ctrl.draft_rows is not None and cons_ctrl.draft_rows.num_free == 8

    def test_stage3_consumer_targets_prefix_aware_packed_and_unpacked(self):
        cfg = minimax_m3_vllm_config(is_producer=False, block_size=128, dcp_size=8)
        worker = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
        worker.vllm_config = cfg
        worker._stage3_draft_sliding_window = 4096

        # Unpacked 4-tag geometry.
        worker._stage3_packed = None
        worker._stage3_row_geometry = {
            TAG_MM3_KV: (1000, 1000),
            TAG_MM3_IDX: (200, 200),
            TAG_MM3_SCALE: (100, 100),
            TAG_MM3_DRAFT: (500, 500),
        }
        # prefix_pages=10 <= first_swa=15 -> local_blocks covers 10..19 (len 10).
        tags, dst_blocks, dst_counts, skips = worker._stage3_minimax_transfer_targets(
            destination_req_id="r1",
            num_tokens=20000,
            skip_tokens=10 * 1024,
            target_blocks=list(range(100, 110)),
        )
        assert tags == [TAG_MM3_KV, TAG_MM3_IDX, TAG_MM3_SCALE, TAG_MM3_DRAFT]
        assert dst_counts == [10, 10, 10, 5]
        assert dst_blocks[-5:] == [105, 106, 107, 108, 109]
        assert skips == [10000, 2000, 1000, 0]

        # prefix_pages=18 > first_swa=15 -> local_blocks covers 18..19 (len 2),
        # draft skips 3 blocks (15, 16, 17).
        tags2, dst_blocks2, dst_counts2, skips2 = (
            worker._stage3_minimax_transfer_targets(
                destination_req_id="r2",
                num_tokens=20000,
                skip_tokens=18 * 1024,
                target_blocks=[118, 119],
            )
        )
        assert dst_counts2 == [2, 2, 2, 2]
        assert dst_blocks2[-2:] == [118, 119]
        assert skips2 == [18000, 3600, 1800, 1500]

        # Packed 2-tag geometry with draft_recv_rows.
        fake_packed = SimpleNamespace(
            has_draft_swa=True,
            draft_sliding_window=4096,
            draft_recv_rows={"r3": [2, 4]},
        )
        worker._stage3_packed = fake_packed
        worker._stage3_row_geometry = {
            TAG_MM3_PACKED: (4702208, 4702208),
            TAG_MM3_DRAFT_PACKED: (655360, 655360),
        }
        ptags, pdst, pcounts, pskips = worker._stage3_minimax_transfer_targets(
            destination_req_id="r3",
            num_tokens=20000,
            skip_tokens=18 * 1024,
            target_blocks=[7, 9],
        )
        assert ptags == [TAG_MM3_PACKED, TAG_MM3_DRAFT_PACKED]
        assert pdst == [7, 9, 2, 4]
        assert pcounts == [2, 2]
        assert pskips == [18 * 4702208, 3 * 655360]

    def test_stage3_unpacked_producer_trims_only_mm3_draft_spans(self, monkeypatch):
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        cfg = minimax_m3_vllm_config(is_producer=True, block_size=128, dcp_size=8)
        worker = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
        worker.vllm_config = cfg
        worker.is_producer = True
        worker.tp_rank = 0
        worker.tp_size = 8
        worker.dp_rank = 0
        worker._stage3_packed = None
        worker._stage3_kimi = False
        worker._stage3_draft_sliding_window = 4096
        worker._raiden_work_unit = object()
        worker._stage3_terminal_sends = {}
        worker._stage3_registered_sends = {}
        worker._stage3_reported_sends = set()
        worker._stage3_send_outcomes = {}
        worker._done_sending = set()
        worker._stage3_row_geometry = {
            TAG_MM3_KV: (4096, 4096),
            TAG_MM3_IDX: (1024, 1024),
            TAG_MM3_SCALE: (512, 512),
            TAG_MM3_DRAFT: (2048, 2048),
        }
        facade = MagicMock()
        worker._require_stage3_controller = lambda: (facade, "127.0.0.1:9999")
        worker._raiden_transfer_parallelism = lambda: 8
        worker._local_raiden_transfer_rank = lambda: 0

        req_meta = SimpleNamespace(
            uuid=55,
            local_block_ids=list(range(20)),
            num_tokens=20000,
            expiration_time=9e9,
        )
        worker._register_stage3_request_row_spans(
            SimpleNamespace(reqs_to_send={"req_unpacked": req_meta}, reqs_to_release={})
        )
        facade.register_request_blocks.assert_called_once()
        pool_spans = facade.register_request_blocks.call_args.kwargs["pool_spans"]
        by_tag = {reg.tag: reg for reg in pool_spans}
        assert len(by_tag[TAG_MM3_KV].spans) == 20
        assert len(by_tag[TAG_MM3_IDX].spans) == 20
        assert len(by_tag[TAG_MM3_SCALE].spans) == 20
        assert len(by_tag[TAG_MM3_DRAFT].spans) == 5
        assert by_tag[TAG_MM3_DRAFT].block_ids == (15, 16, 17, 18, 19)

    def test_stage3_split_packed_hbm_reserve_and_fingerprint_fail_closed(
        self, monkeypatch
    ):
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        kv_cfg = _minimax_unified_kv_cache_config(
            num_blocks=16, block_size=128, sliding_window=4096
        )
        leaves = kv_cfg.kv_cache_groups[0].kv_cache_spec.kv_cache_specs
        grouped_spec = {"g0": kv_cfg.kv_cache_groups[0].kv_cache_spec}

        cfg_base = minimax_m3_vllm_config(
            is_producer=True,
            block_size=128,
            dcp_size=8,
            packed_staging_rows=256,
        )
        cfg_swa = minimax_m3_vllm_config(
            is_producer=True,
            block_size=128,
            dcp_size=8,
            packed_staging_rows=256,
        )
        cfg_swa.kv_transfer_config.kv_connector_extra_config["draft_kv_swa_cap"] = True

        assert not pd_draft_kv_swa_cap(cfg_base)
        assert pd_draft_kv_swa_cap(cfg_swa)
        draft_rows = pd_draft_staging_rows(cfg_swa, leaves)
        assert draft_rows == 256

        # Mismatched explicit draft_packed_staging_rows must fail closed
        # (KVCacheManager requires equal major block dim across storages).
        cfg_bad_rows = minimax_m3_vllm_config(
            is_producer=True,
            block_size=128,
            dcp_size=8,
            packed_staging_rows=256,
        )
        cfg_bad_rows.kv_transfer_config.kv_connector_extra_config.update(
            {"draft_kv_swa_cap": True, "draft_packed_staging_rows": 128}
        )
        with pytest.raises(ValueError, match="major block dimension"):
            pd_draft_staging_rows(cfg_bad_rows, leaves)

        base_reserve = pd_staging_hbm_reserve_bytes(cfg_base, grouped_spec)
        swa_reserve = pd_staging_hbm_reserve_bytes(cfg_swa, grouped_spec)
        expected_swa = packed_staging_hbm_reserve_from_leaves(
            256, leaves, draft_kv_swa_cap=True, draft_rows=draft_rows
        )
        assert swa_reserve == expected_swa
        # Equal row counts mean split target+draft HBM matches baseline closely
        # (only 4 KiB row-alignment rounding per split buffer).
        assert swa_reserve >= base_reserve
        assert swa_reserve - base_reserve <= 256 * 4096

        # Fingerprint checks: split packed matches across distinct row counts,
        # and differs from 1-pool packed or a mismatched sliding window.
        caches = minimax_m3_named_kv_caches(
            num_blocks=8, num_layers=2, num_draft_layers=2
        )
        raw_manifest = build_minimax_m3_pool_manifest(
            named_kv_caches=caches, raw_tensors=(), block_size_tokens=128
        )
        target_pools = [
            raw_manifest.storages[p.storage_index]
            for p in raw_manifest.pools
            if p.tag != TAG_MM3_DRAFT
        ]
        draft_pools = [
            raw_manifest.storages[p.storage_index]
            for p in raw_manifest.pools
            if p.tag == TAG_MM3_DRAFT
        ]
        all_pools = [raw_manifest.storages[p.storage_index] for p in raw_manifest.pools]

        def _fake_layout(t):
            rank = t.ndim
            minor_to_major = tuple(range(rank - 1, -1, -1))
            if rank == 3 and t.element_size() == 1:
                return minor_to_major, ((32, 128),), t.element_size()
            if rank == 3 and t.element_size() == 4:
                tile_r = min(8, int(t.shape[1]))
                return minor_to_major, ((tile_r, 128),), t.element_size()
            packing = int(t.shape[-2])
            return minor_to_major, ((packing, 128), (packing, 1)), t.element_size()

        def _pkg(_name):
            return "test-1.0"

        raw_fp, raw_payload = measured_minimax_m3_layout_fingerprint(
            raw_manifest,
            page_tokens=128,
            tp_size=8,
            dcp_size=8,
            interleave_size=128,
            draft_sliding_window=4096,
            layout_getter=_fake_layout,
            package_version=_pkg,
        )
        raw_fp_off, _ = measured_minimax_m3_layout_fingerprint(
            raw_manifest,
            page_tokens=128,
            tp_size=8,
            dcp_size=8,
            interleave_size=128,
            layout_getter=_fake_layout,
            package_version=_pkg,
        )
        assert raw_fp != raw_fp_off

        def _split_fp(t_rows: int, d_rows: int, sw: int) -> str:
            t_lay = layout_from_tensors(target_pools, num_blocks=8, rows=t_rows)
            d_lay = layout_from_tensors(draft_pools, num_blocks=8, rows=d_rows)
            t_ten = torch.zeros(
                (t_rows, t_lay.row_bytes // STAGING_LANES, STAGING_LANES),
                dtype=torch.int8,
            )
            d_ten = torch.zeros(
                (d_rows, d_lay.row_bytes // STAGING_LANES, STAGING_LANES),
                dtype=torch.int8,
            )
            m = build_multi_packed_pool_manifest(
                [
                    (TAG_MM3_PACKED, "t", t_ten, t_rows, t_lay.row_bytes),
                    (TAG_MM3_DRAFT_PACKED, "d", d_ten, d_rows, d_lay.row_bytes),
                ]
            )
            fp, _ = measured_split_packed_staging_layout_fingerprint(
                schema=MINIMAX_M3_SPLIT_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
                target_tag=TAG_MM3_PACKED,
                draft_tag=TAG_MM3_DRAFT_PACKED,
                raw_manifest=raw_manifest,
                packed_manifest=m,
                target_staging_layout=t_lay,
                draft_staging_layout=d_lay,
                raw_fingerprint=raw_fp,
                raw_payload=raw_payload,
                page_tokens=128,
                tp_size=8,
                dcp_size=8,
                interleave_size=128,
                draft_sliding_window=sw,
                layout_getter=_fake_layout,
                package_version=_pkg,
            )
            return fp

        fp_prod = _split_fp(t_rows=32, d_rows=32, sw=4096)
        fp_cons = _split_fp(t_rows=64, d_rows=64, sw=4096)
        fp_bad_sw = _split_fp(t_rows=32, d_rows=32, sw=2048)
        assert fp_prod == fp_cons
        assert fp_prod != fp_bad_sw

        # build_multi_packed_pool_manifest rejects unequal staging_rows across pools.
        from vllm_torchtpu.distributed.kv_transfer.raiden.pool_manifest import (
            ManifestError,
        )

        with pytest.raises(ManifestError, match="major block dimension"):
            _split_fp(t_rows=32, d_rows=16, sw=4096)

        # Single-pool packed fingerprint must differ from split-packed fingerprint.
        full_lay = layout_from_tensors(all_pools, num_blocks=8, rows=32)
        full_ten = torch.zeros(
            (32, full_lay.row_bytes // STAGING_LANES, STAGING_LANES), dtype=torch.int8
        )
        full_m = build_packed_pool_manifest(
            tag=TAG_MM3_PACKED,
            layer_name="f",
            staging_tensor=full_ten,
            staging_rows=32,
            row_bytes=full_lay.row_bytes,
        )
        fp_single, _ = measured_packed_staging_layout_fingerprint(
            schema=MINIMAX_M3_PACKED_LAYOUT_FINGERPRINT_SCHEMA,
            tag=TAG_MM3_PACKED,
            raw_manifest=raw_manifest,
            packed_manifest=full_m,
            staging_layout=full_lay,
            raw_fingerprint=raw_fp_off,
            raw_payload=raw_payload,
            page_tokens=128,
            tp_size=8,
            dcp_size=8,
            interleave_size=128,
            layout_getter=_fake_layout,
            package_version=_pkg,
        )
        assert fp_prod != fp_single

    def test_stage3_decode_scheduler_marks_prefix_guard_and_quarantine_reclaims_draft(
        self, monkeypatch
    ):
        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_RAIDEN_PREFIX_AWARE_LOAD", "1")
        monkeypatch.setattr(tc, "_prefix_aware_load_enabled", lambda: True)

        cfg = minimax_m3_vllm_config(is_producer=False, block_size=128, dcp_size=8)
        sched = tc.TPURaidenConnectorScheduler(cfg)
        sched._stage3_draft_sliding_window = 4096
        mgr = _FakeKVCacheManager(block_size=1024)
        sched.attach_kv_cache_manager(mgr)
        guard = sched._stage3_draft_prefix_guard
        assert guard is not None

        # Request A: 20,000 tokens (20 blocks), skip_tokens=0 -> 0..14 lack draft.
        req_a_blocks = [SimpleNamespace(block_id=100 + i) for i in range(20)]
        req_a = SimpleNamespace(
            request_id="dec_a",
            num_tokens=20000,
            num_computed_tokens=0,
            kv_transfer_params={
                "req_id": "prefill_a",
                "uuid": 11,
                "num_tokens": 20000,
                "src_controller_address": "127.0.0.1:9999",
                "src_job_name": "p",
                "src_engine_id": "0",
                "src_data_replica_idx": 0,
                "src_parallelism": 8,
            },
        )
        blocks_obj = SimpleNamespace(get_block_ids=lambda: (list(range(100, 120)),))
        sched._update_stage3_state_after_alloc(req_a, blocks_obj, 20000)
        assert guard.missing_block_ids == set(range(100, 115))

        # Populate Decode local prefix cache with Request A's blocks 100..119.
        mgr.cached_blocks = req_a_blocks
        # Shorter sibling Request B (L=10,240, first_swa=6): local hit on blocks
        # 100..108 MUST be truncated to 100..105 (6 blocks) because 106..108 lack draft!
        req_b = SimpleNamespace(
            request_id="dec_b",
            num_tokens=10240,
            kv_transfer_params={"num_tokens": 10239},
        )
        hit_blocks, hit_tokens, _ = mgr.get_computed_blocks(req_b)
        assert hit_tokens == 6 * 1024
        assert [b.block_id for b in hit_blocks.blocks[0]] == list(range(100, 106))

        # Quarantine and draft-row backpressure on PackedStage3StagingController.
        fake_t = MagicMock(pools=["t0"])
        fake_d = MagicMock(pools=["d0"])
        ctrl = PackedStage3StagingController(
            tag=TAG_MM3_PACKED,
            staging=fake_t,
            rows=StagingRows(24),
            chunk_max=8,
            draft_tag=TAG_MM3_DRAFT_PACKED,
            draft_staging=fake_d,
            draft_rows=StagingRows(6),
            draft_sliding_window=4096,
        )
        meta1 = _Stage3LoadMeta(
            uuid=1,
            source_req_id="s1",
            local_block_ids=list(range(20)),
            num_tokens=20000,
            src_controller_address="127.0.0.1:9999",
            src_job_name="p",
            src_engine_id="0",
            src_data_replica_idx=0,
            src_parallelism=8,
            skip_tokens=0,
        )
        assert ctrl.enqueue_load(
            req_id="q1",
            req_meta=meta1,
            local_blocks=list(range(20)),
            synchronous=False,
            logical_block_tokens=1024,
        )
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids={"q1": list(range(20))},
            reclaim_delay_s=100.0,
            on_drop=lambda *_a: None,
            on_dispatch=lambda *_a: None,
            logical_block_tokens=1024,
        )
        assert ctrl.draft_rows is not None and ctrl.draft_rows.num_free == 1
        # Uncertain timeout quarantines BOTH 20 target rows and 5 draft rows.
        ctrl.handle_transfer_outcomes(
            done_recving=[],
            failed_recving=["q1"],
            expired_uncertain={"q1"},
            finished_loads_pending_cleanup=set(),
            load_block_ids={"q1": list(range(20))},
        )
        ctrl.sync_consumer_retirements(tp_group=None, tp_rank=0, reclaim_delay_s=100.0)
        assert "q1" in ctrl.quarantined and "q1" in ctrl.draft_quarantined
        assert ctrl.draft_rows.num_free == 1

        # A second request needing 2 draft rows (usable_draft=1) must fail pre-arm!
        meta2 = _Stage3LoadMeta(
            uuid=2,
            source_req_id="s2",
            local_block_ids=[30, 31],
            num_tokens=2048,
            src_controller_address="127.0.0.1:9999",
            src_job_name="p",
            src_engine_id="0",
            src_data_replica_idx=0,
            src_parallelism=8,
            skip_tokens=0,
        )
        assert ctrl.enqueue_load(
            req_id="q2",
            req_meta=meta2,
            local_blocks=[30, 31],
            synchronous=False,
            logical_block_tokens=1024,
        )
        dropped: list[tuple[str, bool]] = []
        ctrl.drain_pending_loads(
            tp_group=None,
            tp_rank=0,
            aborted_req_ids=set(),
            load_block_ids={"q2": [30, 31]},
            reclaim_delay_s=100.0,
            on_drop=lambda rid, _m, _s, is_aborted: dropped.append((rid, is_aborted)),
            on_dispatch=lambda *_a: None,
            logical_block_tokens=1024,
        )
        assert dropped == [("q2", False)]

        # Expire quarantine -> both target and draft rows return to free pools.
        ctrl.quarantined["q1"] = (ctrl.quarantined["q1"][0], 0.0)
        ctrl.draft_quarantined["q1"] = (ctrl.draft_quarantined["q1"][0], 0.0)
        ctrl.reclaim_expired_quarantine()
        assert ctrl.rows.num_free == 24
        assert ctrl.draft_rows.num_free == 6

    def test_offload_connector_scheduler_and_worker_metadata_end_to_end(self):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingConnectorMetadata,
            RaidenOffloadingWorkerMetadata,
            TPURaidenOffloadingConnector,
            TPURaidenOffloadingScheduler,
        )

        # Scheduler-side end-to-end draft metadata flow (store ack -> commit ->
        # load pin -> finish unpack -> branch cap).
        sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
        sched.config = SimpleNamespace(
            num_workers=2,
            kv_group_configs=(
                SimpleNamespace(
                    group_idx=0,
                    tokens_per_chunk=1024,
                    hashes_per_chunk=1,
                    is_eagle_group=False,
                    sliding_window_size_in_chunks=None,
                ),
            ),
        )
        sched._draft_sliding_window = 4096
        sched._draft_logical_block_tokens = 1024
        sched._draft_sidecar_dir = DraftSwaSidecarDirectory(
            capacity=16,
            sliding_window=4096,
            logical_block_tokens=1024,
            root_blocks=1,
        )
        sched._draft_store_acks = {}
        mgr = _FakeKVCacheManager(block_size=1024)
        sched.attach_kv_cache_manager(mgr)
        assert sched._draft_prefix_guard is not None

        # Reserve store batch for 20-block request -> only root [0] + tail [16..19].
        req_keys = [_key(i) for i in range(20)]
        entries = sched._draft_sidecar_dir.select_store_entries(
            req_keys=req_keys,
            req_num_tokens=20480,
            store_keys=req_keys,
            store_blocks=list(range(20)),
            missing_block_ids=set(),
        )
        reserved = sched._draft_sidecar_dir.reserve_store_batch(entries)
        assert reserved is not None
        batch_id, block_slot_pairs = reserved
        sched._draft_store_acks[batch_id] = 0

        # Worker executes draft_stores on real fp8 draft tensors and builds worker meta.
        caches = minimax_m3_named_kv_caches(
            num_blocks=24, num_layers=1, num_draft_layers=2
        )
        _fill_random_minimax_caches(caches, seed=99)
        draft_pools = [t for t in caches.values() if t.ndim == 5]
        worker = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
        worker.connector_worker = MagicMock()
        worker._early_unpack = False
        worker._staging_ran_for = None
        worker._draft_loads_ran_for = None
        worker._fenced_jobs = {}
        worker._completed_jobs = {}
        worker._unpacked_jobs = {}
        worker._pending_fences = []
        worker._pending_unpacks = []
        worker._pool_sync_tensors = []
        worker._draft_saved_batches = {}
        worker._draft_sidecar = DraftSwaWorkerSidecar(
            draft_pools,
            num_blocks=24,
            capacity=None,
            staging_rows=8,
            programs=_make_cpu_jax_programs,
        )
        step_meta = RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            draft_sidecar_capacity=16,
            draft_stores={batch_id: block_slot_pairs},
        )
        worker._connector_metadata = step_meta
        worker.get_transfer_results(set())
        wmeta1 = worker.build_connector_worker_meta()
        assert isinstance(wmeta1, RaidenOffloadingWorkerMetadata)
        assert wmeta1.draft_saved_batches == {batch_id: 1}
        # Aggregate 2 ranks and commit through the REAL update_connector_output().
        from vllm.v1.outputs import KVConnectorOutput

        sched._staged = None
        sched._fence_pending = {}
        sched._req_status = {}
        sched.manager = MagicMock()
        # Rank 1 alone does not commit yet (num_workers=2).
        sched.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=wmeta1)
        )
        assert not sched._draft_sidecar_dir.has_ready(_key(19))
        # Rank 2 completes the quorum and commits the batch.
        sched.update_connector_output(
            KVConnectorOutput(kv_connector_worker_meta=wmeta1)
        )
        assert sched._draft_sidecar_dir.has_ready(_key(19))
        assert batch_id not in sched._draft_store_acks

        # peek_external_prefix_tokens respects branch-safety cap on forked 10K request.
        sched._raiden_manager = SimpleNamespace(
            count_resident_prefix=lambda keys: len(keys)
        )
        req_fork = SimpleNamespace(
            skip_reading_prefix_cache=False,
            num_tokens=10240,
            block_hashes=[b"blk_%04d" % i for i in range(10)],
        )
        # Main target store claims 9 chunks resident, but chunks 6..8 lack draft KV ->
        # peek must cap at 6 * 1024 = 6144 tokens!
        assert sched.peek_external_prefix_tokens(req_fork, num_local_tokens=0) == 6144
        # Extending 20,480-token request hits all 20 chunks (16..19 ready in sidecar),
        # capped only by peek's `num_tokens - 1 = 20479` limit.
        req_ext = SimpleNamespace(
            skip_reading_prefix_cache=False,
            num_tokens=20480,
            block_hashes=[b"blk_%04d" % i for i in range(20)],
        )
        assert sched.peek_external_prefix_tokens(req_ext, num_local_tokens=0) == 20479


class TestDraftSwaHardeningAndCoverage:
    def test_real_vllm_kv_cache_manager_guard_end_to_end(self):
        from vllm.sampling_params import SamplingParams
        from vllm.utils.hashing import sha256
        from vllm.v1.core.kv_cache_manager import KVCacheManager
        from vllm.v1.core.kv_cache_utils import (
            get_request_block_hasher,
            init_none_hash,
        )
        from vllm.v1.request import Request

        init_none_hash(sha256)

        block_tokens = 128
        sliding_window = 512
        spec = FullAttentionSpec(
            block_size=block_tokens,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.float16,
        )
        kv_cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroupSpec(["model.layers.0.attn"], spec)],
        )
        mgr = KVCacheManager(
            kv_cfg,
            max_model_len=8192,
            scheduler_block_size=block_tokens,
            hash_block_size=block_tokens,
            enable_caching=True,
            use_eagle=False,
        )
        hasher = get_request_block_hasher(block_tokens, sha256)
        guard = attach_draft_swa_prefix_guard(
            mgr, sliding_window=sliding_window, logical_block_tokens=block_tokens
        )

        # Request A: 10 blocks (1,280 tokens). Allocate & cache all 10 blocks,
        # then mark blocks 0..5 as target-only (first_swa(1280, 512, 128) = 6).
        prompt_a = list(range(1280))
        req_a = Request(
            "real_a",
            prompt_a,
            SamplingParams(max_tokens=16),
            None,
            block_hasher=hasher,
        )
        blocks_a0, hit_a0, _ = mgr.get_computed_blocks(req_a)
        assert hit_a0 == 0
        alloc_a = mgr.allocate_slots(
            req_a, num_new_tokens=1280, new_computed_blocks=blocks_a0
        )
        assert alloc_a is not None
        req_a_ids = [b.block_id for b in mgr.get_blocks("real_a").blocks[0]]
        assert len(req_a_ids) == 10
        guard.mark_draft_missing(req_a_ids[:6])
        mgr.free(req_a)

        # Shorter sibling Request B: 7 blocks (896 tokens), first_swa(896,512,128)=3.
        # Raw cache hits blocks 0..5 (768 tokens), where 3..5 lack draft KV ->
        # guard MUST truncate both get_computed_blocks and
        # get_computed_blocks_for_connector to 3 * 128 = 384 tokens!
        req_b = Request(
            "real_b",
            prompt_a[:896],
            SamplingParams(max_tokens=16),
            None,
            block_hasher=hasher,
        )
        blocks_b, hit_b, _ = mgr.get_computed_blocks(req_b)
        assert hit_b == 3 * block_tokens
        assert [b.block_id for b in blocks_b.blocks[0]] == req_a_ids[:3]

        blocks_bc, hit_bc, _, diverged_bc = mgr.get_computed_blocks_for_connector(req_b)
        assert hit_bc == 3 * block_tokens
        assert not diverged_bc
        assert [b.block_id for b in blocks_bc.blocks[0]] == req_a_ids[:3]
        assert guard.truncations == 2

        # Longer sibling Request C: 10 blocks (1,280 tokens), first_swa = 6.
        # Blocks 6..8 HAVE valid draft KV -> full 9-block (1,152-token) hit!
        req_c = Request(
            "real_c",
            prompt_a,
            SamplingParams(max_tokens=16),
            None,
            block_hasher=hasher,
        )
        blocks_c, hit_c, _ = mgr.get_computed_blocks(req_c)
        assert hit_c == 9 * block_tokens
        assert len(blocks_c.blocks[0]) == 9

    def test_multi_connector_rejects_mixed_draft_kv_swa_cap(self, monkeypatch):
        from vllm_torchtpu.distributed.kv_transfer.tpu_multi_connector import (
            _validate_draft_kv_swa_cap_agreement,
        )

        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.delenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", raising=False)

        def _cfg(offload_extra: dict, raiden_extra: dict):
            return SimpleNamespace(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="TPUMultiConnector",
                    kv_connector_extra_config={
                        "connectors": [
                            {
                                "kv_connector": "TPURaidenOffloadingConnector",
                                "kv_connector_extra_config": offload_extra,
                            },
                            {
                                "kv_connector": "TPURaidenConnector",
                                "kv_connector_extra_config": raiden_extra,
                            },
                        ]
                    },
                )
            )

        # Offload ON, Stage-3 OFF -> fail closed.
        with pytest.raises(ValueError, match="draft_kv_swa_cap must agree"):
            _validate_draft_kv_swa_cap_agreement(
                _cfg({"draft_kv_swa_cap": True}, {"draft_kv_swa_cap": False})
            )
        # Offload OFF, Stage-3 ON -> fail closed.
        with pytest.raises(ValueError, match="draft_kv_swa_cap must agree"):
            _validate_draft_kv_swa_cap_agreement(
                _cfg({"draft_kv_swa_cap": False}, {"draft_kv_swa_cap": True})
            )
        # Both OFF -> allowed.
        _validate_draft_kv_swa_cap_agreement(_cfg({}, {}))
        # Single engine-wide env flag enables both consistently -> allowed.
        monkeypatch.setenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", "1")
        _validate_draft_kv_swa_cap_agreement(_cfg({}, {}))
        # Env flag ON but MiniMax admission OFF -> offload ON vs Stage-3 OFF!
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "0")
        with pytest.raises(ValueError, match="draft_kv_swa_cap must agree"):
            _validate_draft_kv_swa_cap_agreement(_cfg({}, {}))

        # TPUConnector routed to Raiden via use_raiden_connector=True MUST also
        # resolve pd_draft_kv_swa_cap and participate in agreement validation.
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.delenv("TPU_RAIDEN_DRAFT_KV_SWA_CAP", raising=False)
        monkeypatch.delenv("TPU_KV_RESHARD_TRANSPORT", raising=False)

        def _tpu_conn_cfg(offload_extra: dict, tpu_extra: dict):
            return SimpleNamespace(
                kv_transfer_config=SimpleNamespace(
                    kv_connector="TPUMultiConnector",
                    kv_connector_extra_config={
                        "connectors": [
                            {
                                "kv_connector": "TPURaidenOffloadingConnector",
                                "kv_connector_extra_config": offload_extra,
                            },
                            {
                                "kv_connector": "TPUConnector",
                                "kv_connector_extra_config": tpu_extra,
                            },
                        ]
                    },
                )
            )

        agree_cfg = _tpu_conn_cfg(
            {"draft_kv_swa_cap": True},
            {"use_raiden_connector": True, "draft_kv_swa_cap": True},
        )
        assert pd_draft_kv_swa_cap(agree_cfg) is True
        _validate_draft_kv_swa_cap_agreement(agree_cfg)

        mismatch_cfg = _tpu_conn_cfg(
            {"draft_kv_swa_cap": True},
            {"use_raiden_connector": True, "draft_kv_swa_cap": False},
        )
        assert pd_draft_kv_swa_cap(mismatch_cfg) is False
        with pytest.raises(ValueError, match="draft_kv_swa_cap must agree"):
            _validate_draft_kv_swa_cap_agreement(mismatch_cfg)

    def test_worker_sidecar_multichunk_load_sync_and_async_pending_store(self):
        # Verify multi-buffer ring zero-stall loads/stores with event retirement,
        # emergency fallback sync when all buffers are busy, async TransferFuture
        # cross-step overlap, multi-chunk batch completion accounting, and
        # bit-exact FP8 roundtrip across all buffers.
        num_blocks = 32
        src_caches = minimax_m3_named_kv_caches(
            num_blocks=num_blocks, num_layers=1, num_draft_layers=2
        )
        dst_caches = minimax_m3_named_kv_caches(
            num_blocks=num_blocks, num_layers=1, num_draft_layers=2
        )
        _fill_random_minimax_caches(src_caches, seed=123)
        _fill_garbage_minimax_caches(dst_caches)
        src_draft = [t for t in src_caches.values() if t.ndim == 5]
        dst_draft = [t for t in dst_caches.values() if t.ndim == 5]

        def _mark_tpu(sidecar: DraftSwaWorkerSidecar) -> None:
            for buf in (*sidecar._store_stagings, *sidecar._load_stagings):
                buf.device = SimpleNamespace(type="tpu")
                buf._indices = lambda vals: torch.tensor(vals, dtype=torch.int32)

        # (1) Load ring: 4 back-to-back loads across 4 buffers -> 0 _sync_wait;
        #     retiring events via poll_store_batches reclaims all 4 buffers so
        #     4 MORE loads also incur 0 _sync_wait.
        load_events_retired: dict[int, bool] = {}
        load_ev_counter = [0]
        load_syncs: list[str] = []
        load_h2d_dev_ids: list[int] = []

        def _rec_load_ev() -> int:
            eid = load_ev_counter[0]
            load_ev_counter[0] += 1
            load_events_retired[eid] = False
            return eid

        def _rec_h2d(host_t, dev_t):
            load_h2d_dev_ids.append(id(dev_t))
            dev_t.copy_(host_t)

        def _rec_sync_wait(tensors):
            is_pools = list(tensors) == list(dst_draft)
            load_syncs.append("sync_wait_pools" if is_pools else "sync_wait_other")

        src_sidecar = DraftSwaWorkerSidecar(
            src_draft,
            num_blocks=num_blocks,
            capacity=32,
            staging_rows=8,
            staging_buffers=4,
            programs=_make_cpu_jax_programs,
        )
        dst_sidecar = DraftSwaWorkerSidecar(
            dst_draft,
            num_blocks=num_blocks,
            capacity=32,
            staging_rows=8,
            staging_buffers=4,
            programs=_make_cpu_jax_programs,
            h2d_fn=_rec_h2d,
            record_event_fn=_rec_load_ev,
            event_retired_fn=lambda eid: load_events_retired[eid],
            enqueue_writes_fn=lambda _t: None,
            sync_wait_fn=_rec_sync_wait,
        )
        _mark_tpu(dst_sidecar)
        store_pairs = [(i, (i * 7) % 32) for i in range(25)]
        assert src_sidecar.store_batch(batch_id=10, pairs=store_pairs) == [10]
        dst_sidecar.host_pool.copy_(src_sidecar.host_pool)

        load_pairs = [((i * 7) % 32, 31 - i) for i in range(25)]
        # 25 pairs / 8 rows = 4 chunks -> uses all 4 distinct load buffers, 0 sync!
        dst_sidecar.load_and_unpack(load_pairs)
        assert load_syncs == []
        assert len(set(load_h2d_dev_ids)) == 4

        # Retire all 4 load events -> poll_store_batches reaps them -> 4 more
        # loads also incur 0 _sync_wait!
        for eid in list(load_events_retired):
            load_events_retired[eid] = True
        assert dst_sidecar.poll_store_batches() == []
        assert len(dst_sidecar._free_load_bufs) == 4
        for i in range(4):
            dst_sidecar.load_and_unpack([load_pairs[i]])
        assert load_syncs == []

        # Emergency fallback: all 4 load buffers are currently unretired -> 5th
        # load triggers EXACTLY 1 _sync_wait(pools) and drains the other 3
        # buffers too, so a 6th load right after does NOT redundantly sync!
        dst_sidecar.load_and_unpack([load_pairs[4]])
        assert load_syncs == ["sync_wait_pools"]
        dst_sidecar.load_and_unpack([load_pairs[5]])
        assert load_syncs == ["sync_wait_pools"]

        for sp, dp in zip(src_draft, dst_draft, strict=True):
            for (sb, _), (_, db) in zip(store_pairs, load_pairs, strict=True):
                assert torch.equal(sp[sb].view(torch.uint8), dp[db].view(torch.uint8))

        # (2) Multi-buffer async store ring with TransferFuture overlap +
        #     multi-chunk completion accounting + D2H-before-TPU drain order.
        store_ev_retired: dict[int, bool] = {}
        store_ev_counter = [0]
        sync_waits: list[list[torch.Tensor]] = []
        d2h_launches: list[tuple[int, int | None]] = []

        class _FakeFuture:
            def __init__(
                self, dev_t: torch.Tensor, host_t: torch.Tensor, n: int | None
            ):
                self._dev_t = dev_t
                self._host_t = host_t
                self._n = n
                self.waited = False

            def wait(self) -> None:
                self.waited = True
                if self._n is not None and self._n < self._dev_t.shape[0]:
                    self._host_t[: self._n].copy_(self._dev_t[: self._n])
                else:
                    self._host_t.copy_(self._dev_t)

        futures: list[_FakeFuture] = []

        def _rec_store_ev() -> int:
            eid = store_ev_counter[0]
            store_ev_counter[0] += 1
            store_ev_retired[eid] = False
            return eid

        def _fake_d2h_async(dev_t, host_t, num_rows):
            d2h_launches.append((id(dev_t), num_rows))
            fut = _FakeFuture(dev_t, host_t, num_rows)
            futures.append(fut)
            return fut

        async_sidecar = DraftSwaWorkerSidecar(
            src_draft,
            num_blocks=num_blocks,
            capacity=32,
            staging_rows=8,
            staging_buffers=4,
            programs=_make_cpu_jax_programs,
            d2h_async_fn=_fake_d2h_async,
            record_event_fn=_rec_store_ev,
            event_retired_fn=lambda eid: store_ev_retired[eid],
            enqueue_writes_fn=lambda _t: None,
            sync_wait_fn=lambda ts: sync_waits.append(list(ts)),
        )
        _mark_tpu(async_sidecar)

        # Batch 1: 11 pairs = 2 chunks (8 + 3) -> bufs 0, 1;
        # Batch 2: 2 pairs -> buf 2; leaves buf 3 FREE! All with 0 sync.
        b1_pairs = [(i, i) for i in range(11)]
        assert async_sidecar.store_batch(batch_id=1, pairs=b1_pairs) == []
        assert async_sidecar.store_batch(batch_id=2, pairs=[(11, 11), (12, 12)]) == []
        assert sync_waits == []
        assert len(async_sidecar._free_store_bufs) == 1
        assert len(async_sidecar._pending_packs) == 3
        assert async_sidecar._batch_remaining_chunks == {1: 2, 2: 1}
        assert d2h_launches == []

        # Retire ONLY chunk 0 of batch 1 (ev 0) -> poll_store_batches launches
        # non-blocking D2H (num_rows=8) into _pending_d2h without waiting or
        # completing batch 1.
        store_ev_retired[0] = True
        assert async_sidecar.poll_store_batches() == []
        assert len(d2h_launches) == 1 and d2h_launches[0][1] == 8
        assert futures[0].waited is False
        assert len(async_sidecar._pending_d2h) == 1

        # Same-step overlap (P2-1): calling store_batch(3) right after
        # poll_store_batches() while buf 3 is free MUST NOT wait on futures[0]!
        assert async_sidecar.store_batch(batch_id=3, pairs=[(13, 13)]) == []
        assert futures[0].waited is False
        assert len(async_sidecar._pending_d2h) == 1
        assert sync_waits == []

        # Next step's poll drains futures[0] -> frees buf 0; batch 1 still has
        # 1 chunk left so it is NOT completed yet!
        assert async_sidecar.poll_store_batches() == []
        assert futures[0].waited is True
        assert async_sidecar._batch_remaining_chunks[1] == 1
        assert len(async_sidecar._free_store_bufs) == 1

        # Fill buf 0 again with Batch 4 (ring is now 4/4 in _pending_packs:
        # b1-c1 on buf 1, b2 on buf 2, b3 on buf 3, b4 on buf 0).
        assert async_sidecar.store_batch(batch_id=4, pairs=[(14, 14)]) == []
        assert sync_waits == []
        assert len(async_sidecar._free_store_bufs) == 0

        # Retire b1-c1 (ev 1) WITHOUT calling poll_store_batches first, then
        # immediately submit Batch 5: store_batch's _promote_retired_packs
        # promotes buf 1 into _pending_d2h while bufs 2, 3, 0 stay in
        # _pending_packs, so _acquire_store_buf MUST drain _pending_d2h
        # (completing batch 1!) with ZERO TPU _sync_wait!
        store_ev_retired[1] = True
        assert async_sidecar.store_batch(batch_id=5, pairs=[(15, 15)]) == [1]
        assert sync_waits == []
        assert futures[-1].waited is True
        assert 1 not in async_sidecar._batch_remaining_chunks

        # Now ALL 4 buffers are unretired in _pending_packs (b2, b3, b4, b5):
        # Batch 6 forces fallback _sync_wait on oldest pack (b2 on buf 2)!
        assert async_sidecar.store_batch(batch_id=6, pairs=[(16, 16)]) == [2]
        assert len(sync_waits) == 1
        assert sync_waits[0] == [async_sidecar._store_stagings[2].tensor]

        # Retire remaining packs -> step N launches async D2H, step N+1 completes.
        for eid in list(store_ev_retired):
            store_ev_retired[eid] = True
        assert async_sidecar.poll_store_batches() == []
        assert len(async_sidecar._pending_d2h) == 4
        assert async_sidecar.poll_store_batches() == [3, 4, 5, 6]
        assert len(async_sidecar._free_store_bufs) == 4
        assert async_sidecar._batch_remaining_chunks == {}

        # Bit-exact fidelity across ALL 4 store ring buffers (0..3) and all 17
        # stored (block, slot) pairs against a CPU-path reference sidecar.
        ref_sidecar = DraftSwaWorkerSidecar(
            src_draft,
            num_blocks=num_blocks,
            capacity=32,
            staging_rows=8,
            staging_buffers=1,
            programs=_make_cpu_jax_programs,
        )
        assert ref_sidecar.store_batch(
            batch_id=99, pairs=[(i, i) for i in range(17)]
        ) == [99]
        for slot in range(17):
            assert torch.equal(
                async_sidecar.host_pool[slot], ref_sidecar.host_pool[slot]
            )

    def test_worker_sidecar_partial_slice_batch_transfer_and_probe_fallback(
        self, monkeypatch
    ):
        """Default TPU batch_transfer path passes copy_sizes_major_dim=[K] when
        precompile's 1-row probe passes, pre-materializes every ring buffer, and
        falls back cleanly to full staging_rows if the probe raises."""
        from torch_tpu._internal import batch_transfer as bt

        num_blocks = 16
        caches = minimax_m3_named_kv_caches(
            num_blocks=num_blocks, num_layers=1, num_draft_layers=2
        )
        _fill_random_minimax_caches(caches, seed=99)
        draft_pools = [t for t in caches.values() if t.ndim == 5]

        def _make_tpu_sim_sidecar(sync_log: list[list[torch.Tensor]]):
            sc = DraftSwaWorkerSidecar(
                draft_pools,
                num_blocks=num_blocks,
                capacity=16,
                staging_rows=8,
                staging_buffers=2,
                programs=_make_cpu_jax_programs,
                record_event_fn=lambda: "ev",
                event_retired_fn=lambda _ev: True,
                enqueue_writes_fn=lambda _t: None,
                sync_wait_fn=lambda ts: sync_log.append(list(ts)),
            )
            for buf in (*sc._store_stagings, *sc._load_stagings):
                buf.device = SimpleNamespace(type="tpu")
                buf._indices = lambda vals: torch.tensor(vals, dtype=torch.int32)
            return sc

        # (1) Probe passes -> _partial_slice_supported=True and [K] slice used.
        calls: list[tuple[str, tuple]] = []

        class _ImmediateFuture:
            def __init__(self, src, dst, k):
                self._src, self._dst, self._k = src, dst, k

            def wait(self):
                if self._k is not None:
                    self._dst[: self._k].copy_(self._src[: self._k])
                else:
                    self._dst.copy_(self._src)

        def _d2h_sync(srcs, dsts, *rest):
            calls.append(("d2h_sync", rest))
            k = rest[2][0] if rest else None
            if k is not None:
                dsts[0][:k].copy_(srcs[0][:k])
            else:
                dsts[0].copy_(srcs[0])

        def _d2h_async(srcs, dsts, *rest):
            calls.append(("d2h_async", rest))
            k = rest[2][0] if rest else None
            return _ImmediateFuture(srcs[0], dsts[0], k)

        def _h2d_sync(srcs, dsts, *rest):
            calls.append(("h2d_sync", rest))
            k = rest[2][0] if rest else None
            if k is not None:
                dsts[0][:k].copy_(srcs[0][:k])
            else:
                dsts[0].copy_(srcs[0])

        monkeypatch.setattr(
            "vllm_torchtpu.offload.draft_swa._is_cpu_tensor", lambda _t: False
        )
        monkeypatch.setattr(bt, "batch_transfer_d2h_sync", _d2h_sync)
        monkeypatch.setattr(bt, "batch_transfer_d2h", _d2h_async)
        monkeypatch.setattr(bt, "batch_transfer_h2d_sync", _h2d_sync)

        sync_log: list[list[torch.Tensor]] = []
        sc_ok = _make_tpu_sim_sidecar(sync_log)
        sc_ok.precompile()
        assert sc_ok._partial_slice_supported is True
        # precompile materialized all 2x2 staging tensors + 2 draft pools = 6!
        assert len(sync_log) == 1
        assert len(sync_log[0]) == 2 * 2 + len(draft_pools)
        assert calls == [
            ("h2d_sync", ([0], [0], [1])),
            ("d2h_sync", ([0], [0], [1])),
            ("d2h_sync", ()),
        ]
        calls.clear()
        sc_ok.store_batch(batch_id=1, pairs=[(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)])
        assert sc_ok.poll_store_batches() == []
        assert calls == [("d2h_async", ([0], [0], [5]))]
        assert sc_ok.poll_store_batches() == [1]
        calls.clear()
        sc_ok.load_and_unpack([(0, 10), (1, 11), (2, 12)])
        assert calls == [("h2d_sync", ([0], [0], [3]))]

        # (2) Probe raises RuntimeError -> falls back cleanly to full transfers.
        calls.clear()

        def _fail_partial_d2h(srcs, dsts, *rest):
            calls.append(("d2h_sync", rest))
            if rest:
                raise RuntimeError("partial slice unsupported")
            dsts[0].copy_(srcs[0])

        monkeypatch.setattr(bt, "batch_transfer_d2h_sync", _fail_partial_d2h)
        sc_fb = _make_tpu_sim_sidecar([])
        sc_fb.precompile()
        assert sc_fb._partial_slice_supported is False
        calls.clear()
        sc_fb.store_batch(batch_id=2, pairs=[(0, 0), (1, 1)])
        assert sc_fb.poll_store_batches() == []
        assert calls == [("d2h_async", ())]
        assert sc_fb.poll_store_batches() == [2]
        calls.clear()
        sc_fb.load_and_unpack([(0, 10), (1, 11)])
        assert calls == [("h2d_sync", ())]

        # (3) Probe succeeds without exception BUT corrupts partial row 0 ->
        # data-fidelity check detects mismatch and falls back to full transfers!
        def _corrupt_partial_d2h(srcs, dsts, *rest):
            if rest:
                dsts[0][: rest[2][0]].fill_(0)
            else:
                dsts[0].copy_(srcs[0])

        monkeypatch.setattr(bt, "batch_transfer_d2h_sync", _corrupt_partial_d2h)
        sc_bad = _make_tpu_sim_sidecar([])
        sc_bad.precompile()
        assert sc_bad._partial_slice_supported is False

    def test_stage3_split_packed_precompile_uses_chunk_max(self, monkeypatch):
        from vllm_torchtpu.distributed.kv_transfer.raiden.packed_staging import (
            PACKED_STAGE3_CHUNK_MAX,
        )

        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")
        monkeypatch.setenv("TPU_RAIDEN_STAGE3_WIRE_DMA", "0")
        cfg = minimax_m3_vllm_config(
            is_producer=True, block_size=128, dcp_size=8, packed_staging_rows=256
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
        # Build matching KV cache config whose page_size_bytes matches caches.
        mla_spec = MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=target_raw_bytes // 128,
            dtype=torch.uint8,
        )
        draft_spec = FullAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            head_size=draft_raw_bytes // (2 * 128),
            dtype=torch.uint8,
            sliding_window=4096,
        )
        leaves_map = {
            "model.layers.0.self_attn": mla_spec,
            "draft.layers.0.self_attn": draft_spec,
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
        worker = TPURaidenConnectorWorker.__new__(TPURaidenConnectorWorker)
        worker.vllm_config = cfg
        worker.is_producer = True
        worker.tp_rank = 0
        worker.tp_size = 8
        worker.dp_rank = 0
        worker._stage3_all_gather = MagicMock()
        worker._stage3_packed = None
        worker._stage3_raw_manifest = None
        worker._stage3_draft_sliding_window = None
        worker._stage3_row_geometry = {}
        worker._raiden_manifest = None
        worker._raiden_transfer_engine = None
        worker._raiden_admission_summary = None
        worker.named_kv_caches = caches

        precompile_calls: list[tuple[int, int]] = []

        class _FakeStaging:
            def __init__(
                self, pools, *, num_blocks, rows, device, dma=False, wide=None
            ):
                self.pools = list(pools)
                self.row_bytes = 4096
                self.layout = SimpleNamespace(
                    rows=rows, row_bytes=self.row_bytes, pools=self.pools
                )
                self.tensor = torch.zeros(
                    (rows, self.row_bytes // STAGING_LANES, STAGING_LANES),
                    dtype=torch.int8,
                )

            def precompile(self, *, max_pairs=None):
                precompile_calls.append((self.layout.rows, int(max_pairs or 0)))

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
        worker._require_stage3_controller = lambda: (MagicMock(), "127.0.0.1:9999")
        worker._construct_raiden_transfer_engine = lambda _s, num_slots=1: MagicMock()
        worker._register_raiden_pools = lambda *_a, **_kw: {}
        worker._register_raiden_stage3_work_unit = lambda **_kw: {}

        fake_runner = SimpleNamespace(kv_cache_config=kv_cfg, kv_cache_raw_tensors=())
        worker._admit_raiden_minimax_kv_cache(fake_runner)
        # Target and draft (both 256 rows matching KVCacheManager equal-major-dim)
        # MUST BOTH precompile to PACKED_STAGE3_CHUNK_MAX (128)!
        assert precompile_calls == [
            (256, PACKED_STAGE3_CHUNK_MAX),
            (256, PACKED_STAGE3_CHUNK_MAX),
        ]

    def test_offload_scheduler_build_meta_flush_lookup_prepare_attach_and_log(
        self, monkeypatch
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
            OffloadingConnectorMetadata,
        )
        from vllm.v1.kv_offload.base import GPULoadStoreSpec

        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingConnectorMetadata,
            TPURaidenOffloadingScheduler,
        )
        from vllm_torchtpu.offload.raiden_store import RaidenLoadStoreSpec

        sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
        sched.config = SimpleNamespace(
            num_workers=1,
            blocks_per_chunk=1,
            kv_group_configs=(
                SimpleNamespace(
                    group_idx=0,
                    tokens_per_chunk=1024,
                    hashes_per_chunk=1,
                    is_eagle_group=False,
                    sliding_window_size_in_chunks=None,
                ),
            ),
        )
        sched._staged = None
        sched._staged_rescue = False
        sched._fresh_block_ids = None
        sched._write_back = None
        sched._wb_urgent = {"req_urgent"}
        sched._wb_owners = {}
        sched._wb_step_load_blocks = 0
        sched._offload_stats = False
        sched._wb_last_log = 0.0
        sched.wb_counters = {
            "steps": 1,
            "allocated_blocks": 2,
            "flushed_requests": 0,
            "dropped_requests": 0,
            "held_requests": 0,
            "late_store_jobs": 0,
        }
        sched._fence_pending = {}
        sched._draft_sliding_window = 4096
        sched._draft_logical_block_tokens = 1024
        sched._draft_sidecar_dir = DraftSwaSidecarDirectory(
            capacity=32,
            sliding_window=4096,
            logical_block_tokens=1024,
            root_blocks=1,
        )
        sched._draft_store_acks = {}
        mgr = _FakeKVCacheManager(block_size=1024)
        sched.attach_kv_cache_manager(mgr)
        assert sched._draft_prefix_guard is not None

        # 1. Real build_connector_meta: normal store -> draft_stores;
        #    urgent store -> draft_urgent_stores; non-urgent flushed store -> SKIPPED!
        keys_norm = [_key(i) for i in range(20)]
        keys_urg = [_key(100 + i) for i in range(20)]
        keys_flushed = [_key(200 + i) for i in range(20)]
        sched._req_status = {
            "req_norm": SimpleNamespace(
                req=SimpleNamespace(num_tokens=20480),
                group_states=[SimpleNamespace(offload_keys=keys_norm)],
            ),
            "req_urgent": SimpleNamespace(
                req=SimpleNamespace(num_tokens=20480),
                group_states=[SimpleNamespace(offload_keys=keys_urg)],
            ),
            "req_flushed": SimpleNamespace(
                req=SimpleNamespace(num_tokens=20480),
                group_states=[SimpleNamespace(offload_keys=keys_flushed)],
            ),
        }

        def _store_job(req_id: str, keys: list, blocks: list[int]):
            return SimpleNamespace(
                req_id=req_id,
                src_spec=GPULoadStoreSpec(blocks, [len(blocks)], [0]),
                dst_spec=RaidenLoadStoreSpec(keys),
            )

        base_meta = OffloadingConnectorMetadata(
            load_jobs={},
            store_jobs={
                1: _store_job("req_norm", keys_norm, list(range(10, 30))),
                2: _store_job("req_urgent", keys_urg, list(range(40, 60))),
                3: _store_job("req_flushed", keys_flushed, list(range(70, 90))),
            },
            jobs_to_flush={3},
        )
        monkeypatch.setattr(
            "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector."
            "OffloadingConnectorScheduler.build_connector_meta",
            lambda _self, _so: base_meta,
        )
        sched._raiden_manager = MagicMock()
        sched._raiden_manager.poll_finished_jobs.return_value = []
        sched._raiden_manager.is_job_launched.return_value = False
        result_meta = sched.build_connector_meta(SimpleNamespace())
        assert isinstance(result_meta, RaidenOffloadingConnectorMetadata)
        assert len(result_meta.draft_stores) == 1
        assert len(result_meta.draft_urgent_stores) == 1
        # Flushed non-urgent job 3's keys must NOT have been reserved in sidecar!
        assert not any(
            k in sched._draft_sidecar_dir._storing_keys for k in keys_flushed
        )

        # Commit req_norm's draft store batch (root [0] + tail [16..19]).
        norm_batch_id = next(iter(result_meta.draft_stores))
        sched._draft_sidecar_dir.commit_store_batch(norm_batch_id)

        # 2. Real _lookup override: forked 10K request hits 9 target chunks ->
        #    capped to 6 * 1024 = 6144 tokens because chunks 6..8 lack draft KV!
        monkeypatch.setattr(
            "vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector."
            "OffloadingConnectorScheduler._lookup",
            lambda _self, _rs, _max=None: 9 * 1024,
        )
        fork_status = SimpleNamespace(
            req=SimpleNamespace(num_tokens=10240),
            num_locally_computed_tokens=0,
            group_states=[SimpleNamespace(offload_keys=keys_norm[:10])],
        )
        assert sched._lookup(fork_status) == 6 * 1024

        # 3. Real _prepare_draft_sidecar_load:
        #    (a) success pins tail [16..18] and marks target-only [0..15] missing!
        load_src_ok = RaidenLoadStoreSpec(keys_norm[:19], pinned=True)
        load_dst_ok = GPULoadStoreSpec(list(range(300, 319)), [19], [0])
        sched._req_status["req_load_ok"] = SimpleNamespace(
            num_locally_computed_tokens=0,
            transfer_jobs={501},
        )
        sched._current_batch_load_jobs = {
            501: SimpleNamespace(src_spec=load_src_ok, dst_spec=load_dst_ok)
        }
        sched._prepare_draft_sidecar_load(
            SimpleNamespace(request_id="req_load_ok", num_tokens=20480)
        )
        assert load_src_ok.pinned is True
        assert sched._draft_prefix_guard.missing_block_ids == set(range(300, 316))

        #    (b) eviction race: tail key missing -> calls abandon_load & pinned=False!
        load_src_race = RaidenLoadStoreSpec(keys_norm[:9], pinned=True)
        load_dst_race = GPULoadStoreSpec(list(range(400, 409)), [9], [0])
        sched._req_status["req_load_race"] = SimpleNamespace(
            num_locally_computed_tokens=0,
            transfer_jobs={502},
        )
        sched._current_batch_load_jobs[502] = SimpleNamespace(
            src_spec=load_src_race, dst_spec=load_dst_race
        )
        sched._prepare_draft_sidecar_load(
            SimpleNamespace(request_id="req_load_race", num_tokens=10240)
        )
        assert load_src_race.pinned is False
        sched._raiden_manager.abandon_load.assert_called_once_with(keys_norm[:9])

        # 4. Real _attach_draft_meta: failed load drops draft_loads AND releases pins!
        failed_meta = RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            finished_load_jobs={501: "req_load_ok"},
            failed_load_req_ids={"req_load_ok"},
        )
        sched._attach_draft_meta(failed_meta, draft_urgent_stores={}, draft_stores={})
        assert failed_meta.draft_loads == []
        assert not sched._draft_sidecar_dir._pins

        # 5. Real _maybe_log_write_back logs draft SWA + prefix guard stats cleanly.
        sched._maybe_log_write_back(interval_s=0.0)

    def test_offload_worker_register_start_load_kv_and_own_storage_assert(
        self, monkeypatch
    ):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingConnectorMetadata,
            TPURaidenOffloadingConnector,
        )

        kv_cfg = _minimax_unified_kv_cache_config(num_blocks=8, block_size=128)
        caches = minimax_m3_named_kv_caches(
            num_blocks=8, num_layers=1, num_draft_layers=1
        )
        target_tensors = [t for t in caches.values() if t.ndim != 5]
        draft_tensors = [t for t in caches.values() if t.ndim == 5]
        kv_map = {
            "model.layers.0.self_attn": target_tensors[0],
            "model.layers.1.self_attn": target_tensors[1],
            "draft.layers.0.self_attn": draft_tensors[0],
        }
        vllm_cfg = SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                kv_connector="TPURaidenOffloadingConnector",
                kv_connector_extra_config={"draft_kv_swa_cap": True},
            )
        )

        # Real register_kv_caches + _init_draft_sidecar: excludes draft storage
        # from canonical target pool and initializes worker sidecar.
        captured_canonical = []
        conn = TPURaidenOffloadingConnector.__new__(TPURaidenOffloadingConnector)
        conn._vllm_config = vllm_cfg
        conn._skip_draft_kv = False
        conn._draft_kv_swa_cap = True
        conn._draft_sidecar_capacity = 8
        conn._staging_blocks = 0
        conn._early_unpack = True
        conn._staging_ran_for = None
        conn._draft_loads_ran_for = None
        conn._draft_sidecar = None
        conn._draft_saved_batches = {}
        conn._fenced_jobs = {}
        conn._completed_jobs = {}
        conn._unpacked_jobs = {}
        conn._pending_fences = []
        conn._pending_unpacks = []
        conn._pool_sync_tensors = []
        conn.connector_worker = SimpleNamespace(
            kv_cache_config=kv_cfg,
            _init_worker=captured_canonical.append,
            start_kv_transfers=lambda _m: None,
            get_finished=lambda _ids: (set(), set()),
        )
        monkeypatch.setattr(
            "vllm_torchtpu.offload.draft_swa.DraftSwaWorkerSidecar.precompile",
            lambda _self: None,
        )
        conn.register_kv_caches(kv_map)
        assert len(captured_canonical) == 1
        # Only the 2 target arrays are in main store; draft array is in sidecar!
        assert len(captured_canonical[0].tensors) == 2
        assert conn._draft_sidecar is not None
        assert len(conn._draft_sidecar.store_staging.pools) == 1

        # Own-storage assert catches a sliced draft view sharing larger storage.
        big = torch.zeros((16, 128), dtype=torch.int8)
        with pytest.raises(AssertionError, match="own its storage"):
            conn._init_draft_sidecar([big[:8]], num_blocks=8, target_staging_hbm=0)

        # Real start_load_kv: runs urgent store AND eager load_and_unpack once;
        # subsequent get_transfer_results must NOT re-run load_and_unpack!
        store_calls: list[tuple[int, list, bool]] = []
        load_calls: list[list] = []
        conn._draft_sidecar = SimpleNamespace(
            ensure_host_pool=lambda _cap: None,
            clear_urgent_pack_tensors=lambda: None,
            consume_urgent_pack_tensors=lambda: [],
            store_batch=lambda bid, pairs, *, urgent=False: (
                store_calls.append((bid, list(pairs), urgent)) or [bid]
            ),
            load_and_unpack=lambda pairs: load_calls.append(list(pairs)),
            poll_store_batches=lambda: [],
            store_staging=SimpleNamespace(pools=[]),
        )
        meta = RaidenOffloadingConnectorMetadata(
            load_jobs={},  # pyrefly: ignore[unexpected-keyword]
            store_jobs={},  # pyrefly: ignore[unexpected-keyword]
            draft_sidecar_capacity=8,
            draft_urgent_stores={7: [(1, 0)]},
            draft_loads=[(2, 3)],
        )
        conn._connector_metadata = meta
        conn.start_load_kv(forward_context=SimpleNamespace())
        assert store_calls == [(7, [(1, 0)], True)]
        assert load_calls == [[(2, 3)]]
        assert conn._draft_saved_batches == {7: 1}
        conn.get_transfer_results(set())
        # Still 1 call: get_transfer_results did not double-unpack!
        assert len(load_calls) == 1

    def test_disable_hybrid_collapsed_scheduler_resolves_dspark_and_fails_closed(
        self, monkeypatch
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole

        from vllm_torchtpu.offload.draft_swa import (
            draft_swa_window_from_vllm_config,
            resolve_draft_swa_window,
        )

        monkeypatch.setenv("TPU_KV_RESHARD_TRANSPORT", "raiden")
        monkeypatch.setenv("TPU_USE_RAIDEN_KV_CACHE_MANAGER", "1")
        monkeypatch.setenv("TPU_RAIDEN_MINIMAX_ADMISSION", "1")

        # Under --disable-hybrid-kv-cache-manager, EngineCore collapses the
        # scheduler's kv_cache_config to a single target FullAttentionSpec with
        # NO draft leaves at all.
        collapsed_scheduler_kv_cfg = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    ["model.layers.0.self_attn"],
                    MLAAttentionSpec(
                        block_size=128,
                        num_kv_heads=1,
                        head_size=576,
                        dtype=torch.uint8,
                    ),
                )
            ],
        )
        worker_kv_cfg = _minimax_unified_kv_cache_config(
            num_blocks=64, block_size=128, sliding_window=4096
        )

        def _make_cfg(hf_config):
            cfg = minimax_m3_vllm_config(is_producer=False, block_size=128, dcp_size=8)
            cfg.kv_transfer_config.kv_connector_extra_config["draft_kv_swa_cap"] = True
            cfg.speculative_config = (
                SimpleNamespace(draft_model_config=SimpleNamespace(hf_config=hf_config))
                if hf_config is not None
                else None
            )
            return cfg

        # 1. Standard MiniMax DSpark hf_config (5 sliding_attention layers, W=4096).
        dspark_hf = SimpleNamespace(
            num_hidden_layers=5,
            layer_types=["sliding_attention"] * 5,
            sliding_window=4096,
        )
        cfg_ok = _make_cfg(dspark_hf)
        assert draft_swa_window_from_vllm_config(cfg_ok) == 4096
        assert resolve_draft_swa_window(cfg_ok, collapsed_scheduler_kv_cfg) == 4096
        assert resolve_draft_swa_window(cfg_ok, worker_kv_cfg) == 4096

        # Nested text_config (pre-configure_dspark_draft wrapper) also resolves 4096.
        cfg_nested = _make_cfg(SimpleNamespace(text_config=dspark_hf))
        assert resolve_draft_swa_window(cfg_nested, collapsed_scheduler_kv_cfg) == 4096

        # dflash_config.use_swa + swa_window_size resolves cleanly too.
        cfg_dflash = _make_cfg(
            SimpleNamespace(
                dflash_config={"use_swa": True, "swa_window_size": 4096},
                layer_types=None,
            )
        )
        assert resolve_draft_swa_window(cfg_dflash, collapsed_scheduler_kv_cfg) == 4096

        # Real TPURaidenConnector(SCHEDULER) initializes cleanly with collapsed
        # kv_cache_config and sets _stage3_draft_sliding_window = 4096!
        monkeypatch.setattr(tc.dist_utils, "get_kv_ports", lambda: 9100)
        monkeypatch.setattr(tc.dist_utils, "get_side_channel_port", lambda: "9600")
        conn = tc.TPURaidenConnector(
            cfg_ok, KVConnectorRole.SCHEDULER, collapsed_scheduler_kv_cfg
        )
        assert conn.connector_scheduler is not None
        assert conn.connector_scheduler._stage3_draft_sliding_window == 4096

        # 2. Negative fail-closed cases:
        # (a) Any full_attention draft layer -> returns None and raises ValueError!
        cfg_mixed = _make_cfg(
            SimpleNamespace(
                num_hidden_layers=5,
                layer_types=["sliding_attention"] * 4 + ["full_attention"],
                sliding_window=4096,
            )
        )
        assert resolve_draft_swa_window(cfg_mixed, collapsed_scheduler_kv_cfg) is None
        assert resolve_draft_swa_window(cfg_mixed, worker_kv_cfg) is None
        with pytest.raises(ValueError, match="all-sliding-window drafter"):
            tc.TPURaidenConnector(
                cfg_mixed, KVConnectorRole.SCHEDULER, collapsed_scheduler_kv_cfg
            )

        # (b) All full_attention layers -> fail closed.
        cfg_full = _make_cfg(
            SimpleNamespace(
                num_hidden_layers=5,
                layer_types=["full_attention"] * 5,
                sliding_window=4096,
            )
        )
        assert resolve_draft_swa_window(cfg_full, collapsed_scheduler_kv_cfg) is None

        # (c) Missing sliding_window (never guess a default) -> fail closed.
        cfg_no_win = _make_cfg(
            SimpleNamespace(
                num_hidden_layers=5,
                layer_types=["sliding_attention"] * 5,
                sliding_window=None,
            )
        )
        assert resolve_draft_swa_window(cfg_no_win, collapsed_scheduler_kv_cfg) is None

        # (d) No speculative_config + collapsed kv_cache_config -> fail closed.
        cfg_no_spec = _make_cfg(None)
        assert resolve_draft_swa_window(cfg_no_spec, collapsed_scheduler_kv_cfg) is None
        with pytest.raises(ValueError, match="all-sliding-window drafter"):
            tc.TPURaidenConnector(
                cfg_no_spec, KVConnectorRole.SCHEDULER, collapsed_scheduler_kv_cfg
            )

        # (e) Disagreement between worker kv_cache_config (4096) and hf_config (2048).
        cfg_mismatch = _make_cfg(
            SimpleNamespace(
                num_hidden_layers=5,
                layer_types=["sliding_attention"] * 5,
                sliding_window=2048,
            )
        )
        with pytest.raises(ValueError, match="sliding_window mismatch"):
            resolve_draft_swa_window(cfg_mismatch, worker_kv_cfg)


class TestDraftSwaCapOnlyMode:
    def test_zero_sidecar_blocks_parsing_capacity_and_directory_semantics(self):
        from vllm_torchtpu.offload.draft_swa import parse_draft_kv_swa_sidecar_blocks

        assert (
            parse_draft_kv_swa_sidecar_blocks({"draft_kv_swa_sidecar_blocks": 0}) == 0
        )
        assert (
            parse_draft_kv_swa_sidecar_blocks({"draft_kv_swa_sidecar_blocks": "0"}) == 0
        )
        with pytest.raises(ValueError, match="non-negative"):
            parse_draft_kv_swa_sidecar_blocks({"draft_kv_swa_sidecar_blocks": -1})

        target_bytes = 4_700_160 * 8
        draft_bytes = 655_360 * 8
        total_host_bytes = 680_000_000_000
        target_blocks, sidecar_blocks = compute_draft_sidecar_capacity(
            total_host_bytes=total_host_bytes,
            target_bytes_per_block=target_bytes,
            draft_bytes_per_block=draft_bytes,
            sliding_window=4096,
            logical_block_tokens=1024,
            explicit_blocks=0,
        )
        assert sidecar_blocks == 0
        assert target_blocks == total_host_bytes // target_bytes
        with pytest.raises(ValueError, match="non-negative"):
            compute_draft_sidecar_capacity(
                total_host_bytes=total_host_bytes,
                target_bytes_per_block=target_bytes,
                draft_bytes_per_block=draft_bytes,
                sliding_window=4096,
                logical_block_tokens=1024,
                explicit_blocks=-1,
            )

        directory = DraftSwaSidecarDirectory(
            capacity=0,
            sliding_window=4096,
            logical_block_tokens=1024,
            root_blocks=12,
        )
        # Stores are fast no-ops with zero skipped-full noise.
        req_keys = [_key(i) for i in range(60)]
        assert (
            directory.select_store_entries(
                req_keys=req_keys,
                req_num_tokens=60 * 1024,
                store_keys=req_keys,
                store_blocks=list(range(1, 61)),
                missing_block_ids=set(),
            )
            == []
        )
        assert directory.reserve_store_batch([(req_keys[0], 1)]) is None
        assert directory.store_skipped_full == 0

        # Long prompt (75 blocks, first_swa=71): Decode [0..56) is strictly below
        # first_swa, so ALL 56 host blocks hit target-only with 0 branch caps!
        long_keys = [_key(i) for i in range(56)]
        assert (
            directory.cap_host_hit_chunks(
                prompt_tokens=75 * 1024,
                local_chunks=0,
                candidate_host_chunks=56,
                keys=long_keys,
            )
            == 56
        )
        prepared = directory.prepare_load(
            load_id=1,
            keys=long_keys,
            device_block_ids=list(range(10, 66)),
            prompt_tokens=75 * 1024,
            local_chunks=0,
        )
        assert prepared == ([], list(range(10, 66)))

        # Short prompt (20 blocks, first_swa=16): hits strictly below 16 are kept;
        # blocks >= 16 are capped (lossless) and prepare_load fails closed if >=16.
        short_keys = [_key(i) for i in range(20)]
        assert (
            directory.cap_host_hit_chunks(
                prompt_tokens=20 * 1024,
                local_chunks=0,
                candidate_host_chunks=20,
                keys=short_keys,
            )
            == 16
        )
        assert (
            directory.prepare_load(
                load_id=2,
                keys=short_keys,
                device_block_ids=list(range(10, 30)),
                prompt_tokens=20 * 1024,
                local_chunks=0,
            )
            is None
        )

    def test_cap_only_worker_skips_sidecar_allocation_and_rejects_draft_meta(
        self, monkeypatch
    ):
        from vllm_torchtpu.offload.raiden_connector import (
            RaidenOffloadingConnectorMetadata,
            TPURaidenOffloadingConnector,
        )

        kv_cfg = _minimax_unified_kv_cache_config(num_blocks=8, sliding_window=4096)
        conn = object.__new__(TPURaidenOffloadingConnector)
        conn._draft_kv_swa_cap = True
        conn._skip_draft_kv = False
        conn._draft_sidecar_capacity = 0
        conn._draft_sidecar = None
        conn._staging_blocks = 0
        conn._staging = None
        conn._staging_ran_for = None
        conn._early_unpack = False
        conn._pool_sync_tensors = []
        conn._pending_fences = []
        conn._pending_unpacks = []
        conn._fenced_jobs = {}
        conn._completed_jobs = {}
        conn._unpacked_jobs = {}
        conn._draft_saved_batches = None
        conn._draft_loads_ran_for = None

        init_calls: list[int] = []
        monkeypatch.setattr(
            conn, "_init_draft_sidecar", lambda *a, **kw: init_calls.append(1)
        )
        worker = MagicMock()
        worker.kv_cache_config = kv_cfg
        conn.connector_worker = worker

        kv_caches = {
            "model.layers.0.self_attn": torch.zeros((8, 128, 576), dtype=torch.uint8),
            "model.layers.1.self_attn": torch.zeros((8, 128, 576), dtype=torch.uint8),
            "draft.layers.0.self_attn": torch.zeros(
                (8, 128, 4, 128), dtype=torch.float8_e4m3fn
            ),
        }
        conn.register_kv_caches(kv_caches)
        # Worker must strip draft arrays from Raiden AND skip _init_draft_sidecar.
        assert init_calls == []
        assert conn._draft_sidecar is None
        registered = worker._init_worker.call_args.args[0]
        assert len(registered.tensors) == 2

        # Empty draft metadata succeeds cleanly; non-empty draft metadata asserts.
        empty_meta = RaidenOffloadingConnectorMetadata(load_jobs=[], store_jobs=[])
        conn._connector_metadata = empty_meta
        worker.get_finished.return_value = (set(), set())
        worker.get_transfer_results.return_value = MagicMock(
            finished_sending=set(), finished_recving=set(), failed_recving=set()
        )
        conn.start_load_kv(MagicMock())
        conn.get_transfer_results(set())

        bad_meta = RaidenOffloadingConnectorMetadata(
            load_jobs=[], store_jobs=[], draft_loads=[(0, 1)]
        )
        conn._connector_metadata = bad_meta
        with pytest.raises(AssertionError, match="cap-only worker"):
            conn.start_load_kv(MagicMock())
        with pytest.raises(AssertionError, match="cap-only worker"):
            conn.get_transfer_results(set())

    def test_auto_pool_spec_publishes_zero_sidecar_capacity_immediately(self):
        from unittest.mock import patch

        from vllm_torchtpu.offload import raiden_store as rs

        kv_cfg = _minimax_unified_kv_cache_config(num_blocks=8, sliding_window=4096)
        draft_hf_cfg = SimpleNamespace(
            num_hidden_layers=5,
            layer_types=["sliding_attention"] * 5,
            sliding_window=4096,
        )
        vllm_cfg = SimpleNamespace(
            model_config=SimpleNamespace(
                model="MiniMax-M3",
                revision="main",
                quantization="fp8",
                is_hybrid=False,
            ),
            cache_config=SimpleNamespace(prefix_caching_hash_algo="sha256"),
            speculative_config=SimpleNamespace(
                draft_model_config=SimpleNamespace(hf_config=draft_hf_cfg)
            ),
            parallel_config=SimpleNamespace(
                data_parallel_rank=0,
                data_parallel_rank_local=0,
                data_parallel_index=0,
                cp_kv_cache_interleave_size=128,
            ),
            kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        )

        def _make_spec(extra: dict[str, object]) -> rs.TPURaidenStoreOffloadingSpec:
            offload_cfg = SimpleNamespace(
                extra_config=dict(extra),
                enable_kv_cache_events=False,
                groups=[SimpleNamespace(group_id=0, tokens_per_block=1024)],
                cache=SimpleNamespace(tokens_per_hash=1024, blocks_per_chunk=1),
                parallel=SimpleNamespace(
                    tp_size=8,
                    pp_size=1,
                    pcp_size=1,
                    dcp_size=8,
                    world_size=8,
                ),
                worker_kv_bytes_per_block=45_000_000 // 8,
                engine_id="engine",
            )
            with (
                patch.object(
                    rs,
                    "resolve_kernel_geometry",
                    return_value=(
                        128,
                        {(128, 1, 576), (128, 1, 64)},
                        {torch.bfloat16, torch.float8_e4m3fn},
                        128,
                    ),
                ),
                patch.object(rs, "resolve_block_major_contract", return_value=None),
                patch.object(
                    rs, "all_ranks_kv_bytes_per_block", return_value=45_000_000
                ),
                patch.object(
                    rs, "all_ranks_draft_kv_bytes_per_block", return_value=5_000_000
                ),
                patch.object(rs, "_engine_nnodes", return_value=1),
            ):
                return rs.TPURaidenStoreOffloadingSpec(offload_cfg, vllm_cfg, kv_cfg)

        spec_auto_zero = _make_spec(
            {
                "cpu_bytes_to_use": "auto",
                "staging_blocks": 32,
                "draft_kv_swa_cap": True,
                "draft_kv_swa_sidecar_blocks": 0,
            }
        )
        spec_auto_default = _make_spec(
            {
                "cpu_bytes_to_use": "auto",
                "staging_blocks": 32,
                "draft_kv_swa_cap": True,
            }
        )
        # Workers see 0 immediately during register_kv_caches() even under auto.
        assert spec_auto_zero.draft_sidecar_capacity_blocks == 0
        assert spec_auto_default.draft_sidecar_capacity_blocks is None
        # Both share the exact same RDMA target-KV global registry namespace.
        assert spec_auto_zero.key_namespace == spec_auto_default.key_namespace

    def test_cap_only_scheduler_skips_draft_store_candidate_collection(self):
        from vllm_torchtpu.offload.raiden_connector import TPURaidenOffloadingScheduler
        from vllm_torchtpu.offload.raiden_store import RaidenOffloadingManager

        mgr = RaidenOffloadingManager.__new__(RaidenOffloadingManager)
        mgr._allow_remote_reads = True

        sched = TPURaidenOffloadingScheduler.__new__(TPURaidenOffloadingScheduler)
        sched._draft_sidecar_dir = DraftSwaSidecarDirectory(
            capacity=0, sliding_window=4096, logical_block_tokens=1024, root_blocks=1
        )
        sched._store_chunk_min = 0
        sched._store_chunk_max = 56
        sched._raiden_manager = mgr
        assert sched._draft_sidecar_stores_enabled() is False
        assert sched._allow_out_of_range_draft_stores() is False

        sched._draft_sidecar_dir = DraftSwaSidecarDirectory(
            capacity=4, sliding_window=4096, logical_block_tokens=1024, root_blocks=1
        )
        assert sched._draft_sidecar_stores_enabled() is True
        assert sched._allow_out_of_range_draft_stores() is True
