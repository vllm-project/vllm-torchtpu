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
"""Unit tests for opt-in prefix-cache diagnostics and prompt-checkpoint pinning."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

from vllm.v1.core import block_pool as block_pool_mod
from vllm.v1.core import kv_cache_coordinator as coord_mod
from vllm.v1.core import kv_cache_manager as kcm_mod
from vllm.v1.core import kv_cache_utils
from vllm.v1.core import single_type_kv_cache_manager as st_mod
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

from vllm_torchtpu import envs, prefix_cache_pinning


class _FakeBlock:
    def __init__(self, block_id: int, *, is_null: bool = False, block_hash=None):
        self.block_id = block_id
        self.is_null = is_null
        self.block_hash = block_hash


def test_defaults_off_and_install_noop(monkeypatch):
    assert envs.VLLM_TPU_LOG_PREFIX_CACHE_EVENTS is False
    assert envs.VLLM_TPU_PIN_PROMPT_MAMBA_CKPT is False
    monkeypatch.setattr(envs, "VLLM_TPU_LOG_PREFIX_CACHE_EVENTS", False)
    monkeypatch.setattr(envs, "VLLM_TPU_PIN_PROMPT_MAMBA_CKPT", False)
    assert prefix_cache_pinning.install_patches() is False


def test_pin_prompt_mamba_ckpt_keeps_anchor_until_free(monkeypatch):
    orig_remove_range = st_mod.MambaManager._remove_blocks_in_range
    orig_remove_skipped = st_mod.MambaManager.remove_skipped_blocks
    orig_pop_free = st_mod.MambaManager.pop_blocks_for_free
    try:
        prefix_cache_pinning._patch_pin_prompt_mamba_ckpt()
        null_blk = _FakeBlock(0, is_null=True)
        b1, b3, b4 = (_FakeBlock(i) for i in (1, 3, 4))
        b2 = _FakeBlock(2, block_hash=b"h2")
        freed_ids: list[int] = []

        mgr = st_mod.MambaManager.__new__(st_mod.MambaManager)
        mgr.mamba_cache_mode = "align"
        mgr.block_size = 1152
        mgr._null_block = null_blk
        mgr.kv_cache_spec = MambaSpec(
            shapes=((1,),),
            dtypes=(__import__("torch").float32,),
            block_size=1152,
            mamba_cache_mode="align",
        )
        mgr.req_to_blocks = {"r0": [b1, b2, b3, b4]}
        mgr._num_retired_blocks = {}
        mgr.last_state_block_idx = {"r0": 1}
        mgr._allocated_block_reqs = {"r0"}
        mgr._checkpoints = {}
        mgr._producer_partial_tail_reqs = {}
        mgr._pending_boundary_state_offloads = []
        mgr.num_cached_block = {}
        mgr._partial_hit_reqs = {}
        mgr.block_pool = SimpleNamespace(
            free_blocks=lambda blks: freed_ids.extend(b.block_id for b in blks)
        )
        monkeypatch.setattr(mgr, "get_num_skipped_tokens", lambda n: (n // 1152) * 1152)

        # Prompt length 3000 -> cdiv(3000, 1152) - 1 = 2 -> highest index < 2 is 1.
        mgr.remove_skipped_blocks(
            "r0", processed_computed_tokens=4608, num_prompt_tokens=3000
        )
        assert mgr.req_to_blocks["r0"][1] is b2
        assert 2 not in freed_ids
        assert set(freed_ids) == {1, 3, 4}

        # Decoding further does not free b2.
        mgr.remove_skipped_blocks(
            "r0", processed_computed_tokens=6000, num_prompt_tokens=None
        )
        assert mgr.req_to_blocks["r0"][1] is b2
        assert 2 not in freed_ids

        # Request finish releases b2 cleanly via pop_blocks_for_free.
        mgr.free("r0")
        assert 2 in freed_ids
        assert "r0" not in prefix_cache_pinning._pinned_map(mgr)
    finally:
        st_mod.MambaManager._remove_blocks_in_range = orig_remove_range
        st_mod.MambaManager.remove_skipped_blocks = orig_remove_skipped
        st_mod.MambaManager.pop_blocks_for_free = orig_pop_free


def test_pin_prompt_mamba_ckpt_waits_for_chunked_prefill_anchor(monkeypatch):
    orig_remove_range = st_mod.MambaManager._remove_blocks_in_range
    orig_remove_skipped = st_mod.MambaManager.remove_skipped_blocks
    orig_pop_free = st_mod.MambaManager.pop_blocks_for_free
    try:
        prefix_cache_pinning._patch_pin_prompt_mamba_ckpt()
        null_blk = _FakeBlock(0, is_null=True)
        # Prompt=50000, block_size=1152, lookahead=1 -> anchor_pos=49536, anchor_idx=42.
        prompt_len = 50000
        block_size = 1152
        anchor_idx = 42
        freed_ids: list[int] = []
        mgr = st_mod.MambaManager.__new__(st_mod.MambaManager)
        mgr.mamba_cache_mode = "align"
        mgr.block_size = block_size
        mgr._null_block = null_blk
        mgr.drop_eagle_checkpoint_block = False
        mgr.kv_cache_spec = MambaSpec(
            shapes=((1,),),
            dtypes=(__import__("torch").float32,),
            block_size=block_size,
            mamba_cache_mode="align",
        )
        blocks = [_FakeBlock(i + 1) for i in range(6)]
        mgr.req_to_blocks = {"x0": blocks}
        mgr._num_retired_blocks = {}
        mgr.last_state_block_idx = {}
        mgr._allocated_block_reqs = {"x0"}
        mgr._checkpoints = {}
        mgr._producer_partial_tail_reqs = {}
        mgr._pending_boundary_state_offloads = []
        mgr.num_cached_block = {}
        mgr._partial_hit_reqs = {}
        mgr.block_pool = SimpleNamespace(
            num_hash_lookahead_tokens=1,
            free_blocks=lambda blks: freed_ids.extend(b.block_id for b in blks),
        )
        monkeypatch.setattr(
            mgr, "get_num_skipped_tokens", lambda n: (n // block_size) * block_size
        )

        # Chunk 1: len(blocks)=6 < 43; must NOT lock pin at chunk-1 end (idx 5).
        mgr.remove_skipped_blocks(
            "x0", processed_computed_tokens=6912, num_prompt_tokens=prompt_len
        )
        assert "x0" not in prefix_cache_pinning._pinned_map(mgr)

        # Speculative block reaches idx 42 before 49536 is computed; must NOT pin.
        blocks.extend(_FakeBlock(i + 1) for i in range(6, 43))
        mgr.remove_skipped_blocks(
            "x0", processed_computed_tokens=48384, num_prompt_tokens=prompt_len
        )
        assert "x0" not in prefix_cache_pinning._pinned_map(mgr)

        # Unhashed block at idx 42 even at 49536; must NOT pin.
        mgr.remove_skipped_blocks(
            "x0", processed_computed_tokens=49536, num_prompt_tokens=prompt_len
        )
        assert "x0" not in prefix_cache_pinning._pinned_map(mgr)

        # Once idx 42 holds hashed prompt-end ckpt and prefill finishes: pin idx 42.
        anchor_blk = _FakeBlock(999, block_hash=b"anchor")
        blocks[anchor_idx] = anchor_blk
        blocks.append(_FakeBlock(1000))
        mgr.last_state_block_idx["x0"] = anchor_idx
        mgr.remove_skipped_blocks(
            "x0", processed_computed_tokens=50000, num_prompt_tokens=prompt_len
        )
        assert prefix_cache_pinning._pinned_map(mgr)["x0"] == anchor_idx
        assert mgr.req_to_blocks["x0"][anchor_idx] is anchor_blk
        assert 999 not in freed_ids

        # Decoding past the anchor still preserves it until free.
        mgr.remove_skipped_blocks(
            "x0", processed_computed_tokens=54000, num_prompt_tokens=prompt_len
        )
        assert mgr.req_to_blocks["x0"][anchor_idx] is anchor_blk
        assert 999 not in freed_ids

        mgr.free("x0")
        assert 999 in freed_ids
        assert "x0" not in prefix_cache_pinning._pinned_map(mgr)
    finally:
        st_mod.MambaManager._remove_blocks_in_range = orig_remove_range
        st_mod.MambaManager.remove_skipped_blocks = orig_remove_skipped
        st_mod.MambaManager.pop_blocks_for_free = orig_pop_free


def test_record_step_bucket_aggregates_and_flushes(caplog, monkeypatch):
    monkeypatch.setitem(prefix_cache_pinning._BUCKET_STATS_STATE, "steps", 0)
    monkeypatch.setitem(prefix_cache_pinning._BUCKET_STATS_STATE, "decode", {})
    monkeypatch.setitem(prefix_cache_pinning._BUCKET_STATS_STATE, "prefill", {})
    with caplog.at_level(logging.INFO, logger=prefix_cache_pinning.logger.name):
        prefix_cache_pinning.record_step_bucket(
            sched_tokens=0, bucket_tokens=16, has_prefill=False, flush_interval=3
        )
        prefix_cache_pinning.record_step_bucket(
            sched_tokens=128, bucket_tokens=128, has_prefill=False, flush_interval=3
        )
        prefix_cache_pinning.record_step_bucket(
            sched_tokens=7004, bucket_tokens=8192, has_prefill=True, flush_interval=3
        )
        assert not [
            r for r in caplog.records if "PREFIX_CACHE_BUCKET_STATS " in r.getMessage()
        ]
        prefix_cache_pinning.record_step_bucket(
            sched_tokens=7500, bucket_tokens=8192, has_prefill=True, flush_interval=3
        )
    lines = [
        r.getMessage()
        for r in caplog.records
        if "PREFIX_CACHE_BUCKET_STATS " in r.getMessage()
    ]
    assert len(lines) == 1
    payload = json.loads(lines[0].split("PREFIX_CACHE_BUCKET_STATS ", 1)[1])
    assert payload["steps"] == 3
    assert payload["decode"] == {
        "count": 1,
        "hist": {"128": 1},
        "le_7168_in_8192": 0,
        "pad_ratio": 1.0,
        "sum_bucket": 128,
        "sum_scheduled": 128,
    }
    assert payload["prefill"] == {
        "count": 2,
        "hist": {"8192": 2},
        "le_7168_in_8192": 1,
        "pad_ratio": round(16384 / 14504, 4),
        "sum_bucket": 16384,
        "sum_scheduled": 14504,
    }


def test_prefix_cache_event_log_emits_breakdown_and_evictions(monkeypatch, caplog):
    from vllm.v1.core.sched import scheduler as sched_mod

    orig_get_computed = kcm_mod.KVCacheManager.get_computed_blocks
    orig_find = coord_mod.HybridKVCacheCoordinator.find_longest_cache_hit
    orig_evict = block_pool_mod.BlockPool._maybe_evict_cached_block
    orig_after = sched_mod.Scheduler._update_after_schedule
    orig_update = sched_mod.Scheduler.update_from_output
    try:
        # Install minimal stubs before patching so orig_* delegates cleanly.
        kcm_mod.KVCacheManager.get_computed_blocks = (
            lambda self, req, max_len=None: self.coordinator.find_longest_cache_hit(
                [], 4096
            )
        )
        coord_mod.HybridKVCacheCoordinator.find_longest_cache_hit = (
            lambda self, _hashes, _max: (([]), 1152, 2304)
        )
        block_pool_mod.BlockPool._maybe_evict_cached_block = lambda self, _blk: True

        prefix_cache_pinning._patch_prefix_cache_event_log()

        fake_pool = block_pool_mod.BlockPool.__new__(block_pool_mod.BlockPool)
        h_gid2 = kv_cache_utils.make_block_hash_with_group_id(
            kv_cache_utils.BlockHash(b"abcd"), 2
        )
        assert fake_pool._maybe_evict_cached_block(_FakeBlock(7, block_hash=h_gid2))
        assert fake_pool._maybe_evict_cached_block(_FakeBlock(8, block_hash=h_gid2))

        mamba_spec = MambaSpec(
            shapes=((1,),),
            dtypes=(__import__("torch").float32,),
            block_size=1152,
            mamba_cache_mode="align",
        )
        attn_spec = FullAttentionSpec(
            block_size=1152,
            num_kv_heads=1,
            head_size=64,
            dtype=__import__("torch").bfloat16,
        )
        fake_coord = coord_mod.HybridKVCacheCoordinator.__new__(
            coord_mod.HybridKVCacheCoordinator
        )
        fake_coord.attention_groups = [
            (attn_spec, [0], None, False),
            (mamba_spec, [1, 2], None, False),
        ]
        fake_coord.single_type_managers = [SimpleNamespace(block_pool=fake_pool)]
        fake_coord.find_longest_cache_hit_per_group = lambda _h, _m: (
            ([], [], []),
            (3456, 1152, 2304),
        )
        fake_kcm = kcm_mod.KVCacheManager.__new__(kcm_mod.KVCacheManager)
        fake_kcm.coordinator = fake_coord

        with caplog.at_level(logging.INFO, logger=prefix_cache_pinning.logger.name):
            fake_kcm.get_computed_blocks(
                SimpleNamespace(request_id="req-42", num_tokens=5000)
            )

        lines = [
            r.getMessage()
            for r in caplog.records
            if "PREFIX_CACHE_EVENT " in r.getMessage()
        ]
        assert len(lines) == 1
        payload = json.loads(lines[0].split("PREFIX_CACHE_EVENT ", 1)[1])
        assert payload == {
            "attn_hit": 3456,
            "evicted_by_group": {"2": 2},
            "final_hit": 1152,
            "mamba_hit": 1152,
            "prompt_len": 5000,
            "req_id": "req-42",
            "uncached_common_prefix": 2304,
        }
    finally:
        kcm_mod.KVCacheManager.get_computed_blocks = orig_get_computed
        coord_mod.HybridKVCacheCoordinator.find_longest_cache_hit = orig_find
        block_pool_mod.BlockPool._maybe_evict_cached_block = orig_evict
        sched_mod.Scheduler._update_after_schedule = orig_after
        sched_mod.Scheduler.update_from_output = orig_update


def test_prefill_sched_steps_emits_once_at_first_token_and_prunes_aborted(caplog):
    from vllm.v1.core.sched import scheduler as sched_mod

    orig_after = sched_mod.Scheduler._update_after_schedule
    orig_update = sched_mod.Scheduler.update_from_output
    try:

        def fake_after(self, sched_out):
            for rid, n in sched_out.num_scheduled_tokens.items():
                self.requests[rid].num_computed_tokens += n

        def fake_update(self, _sched_out, runner_out):
            for rid in runner_out.get("aborted", ()):
                self.requests.pop(rid, None)
            return runner_out["outputs"]

        sched_mod.Scheduler._update_after_schedule = fake_after
        sched_mod.Scheduler.update_from_output = fake_update
        prefix_cache_pinning._patch_prefill_sched_steps_log()

        sched = sched_mod.Scheduler.__new__(sched_mod.Scheduler)
        sched.requests = {
            "r1": SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=1000),
            "r_abort": SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=1000),
        }

        with caplog.at_level(logging.INFO, logger=prefix_cache_pinning.logger.name):
            # Step 1: chunk 1 of r1 (400/1000) and r_abort (300/1000)
            sched._update_after_schedule(
                SimpleNamespace(num_scheduled_tokens={"r1": 400, "r_abort": 300})
            )
            sched.update_from_output(None, {"outputs": {}})
            # Step 2: chunk 2 of r1 completes prefill (1000/1000); r_abort aborted
            sched._update_after_schedule(
                SimpleNamespace(num_scheduled_tokens={"r1": 600})
            )
            sched.update_from_output(
                None,
                {
                    "aborted": ("r_abort",),
                    "outputs": {
                        0: SimpleNamespace(
                            outputs=[
                                SimpleNamespace(request_id="r1", new_token_ids=[11])
                            ]
                        )
                    },
                },
            )
            # Step 3: decode step for r1 must not increment or re-emit
            sched._update_after_schedule(
                SimpleNamespace(num_scheduled_tokens={"r1": 1})
            )
            sched.update_from_output(
                None,
                {
                    "outputs": {
                        0: SimpleNamespace(
                            outputs=[
                                SimpleNamespace(request_id="r1", new_token_ids=[12])
                            ]
                        )
                    }
                },
            )

        lines = [
            r.getMessage()
            for r in caplog.records
            if "PREFIX_CACHE_PREFILL_STEPS " in r.getMessage()
        ]
        assert len(lines) == 1
        assert json.loads(lines[0].split("PREFIX_CACHE_PREFILL_STEPS ", 1)[1]) == {
            "prefill_sched_steps": 2,
            "req_id": "r1",
        }
        assert prefix_cache_pinning._prefill_step_counts(sched) == {}
    finally:
        sched_mod.Scheduler._update_after_schedule = orig_after
        sched_mod.Scheduler.update_from_output = orig_update
