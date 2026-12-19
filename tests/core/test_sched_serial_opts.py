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
"""CPU unit tests for high-concurrency engine-core optimizations."""

from __future__ import annotations

import array
import pickle
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import (
    kv_twin_groups,
    newreq_blkarr,
)
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    MultiGroupBlockTable,
    SlotMappingMode,
)
from vllm_torchtpu.runner.vllm_v1.worker.gpu_input_batch import InputBatch
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


class TestNewreqBlkarr:
    def test_vllm_and_worker_sha256_match(self):
        from_req = NewRequestData.__dict__["from_request"].__func__
        assert (
            newreq_blkarr.source_sha256(from_req) == newreq_blkarr.FROM_REQUEST_SHA256
        )
        assert (
            newreq_blkarr.source_sha256(InputBatch.add_request)
            == newreq_blkarr.ADD_REQUEST_SHA256
        )
        assert (
            newreq_blkarr.source_sha256(
                BlockTable.append_row,
                BlockTable.add_row,
                MultiGroupBlockTable.append_row,
                MultiGroupBlockTable.add_row,
                GPUModelRunner._update_states,
            )
            == newreq_blkarr.WORKER_DEPS_SHA256
        )

    def test_packed_block_ids_roundtrip_fallback_and_block_table_compat(self):
        groups = ([1, 2, 3], [], [10, 20])
        packed = newreq_blkarr.PackedBlockIds(groups)
        # Engine-side sees the original lists live.
        groups[0].append(4)
        assert packed[0] == [1, 2, 3, 4]

        unpacked = pickle.loads(pickle.dumps(packed))
        assert isinstance(unpacked, tuple)
        assert all(isinstance(g, array.array) and g.typecode == "i" for g in unpacked)
        assert [list(g) for g in unpacked] == [[1, 2, 3, 4], [], [10, 20]]

        # Worker-side BlockTable and extend work seamlessly on unpacked arrays.
        bt = BlockTable(
            block_size=16,
            max_num_reqs=4,
            max_num_blocks_per_req=8,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            cp_kv_cache_interleave_size=1,
            slot_mapping_mode=SlotMappingMode.NONE,
        )
        bt.add_row(unpacked[0], 0)
        assert bt.get_numpy_array()[0, :4].tolist() == [1, 2, 3, 4]
        unpacked[0].extend([99])
        assert list(unpacked[0]) == [1, 2, 3, 4, 99]

        # Overflow falls back cleanly to plain tuple of lists.
        overflow = newreq_blkarr.PackedBlockIds(([1 << 40],))
        rt = pickle.loads(pickle.dumps(overflow))
        assert type(rt) is tuple and type(rt[0]) is list
        assert rt == ([1 << 40],)

    def test_patch_newreq_blkarr_from_request_and_fallbacks(self, monkeypatch):
        monkeypatch.delenv("VLLM_TPU_NEWREQ_BLKARR", raising=False)
        assert newreq_blkarr.patch_newreq_blkarr() is None

        orig_from_request = NewRequestData.__dict__["from_request"]
        monkeypatch.setattr(NewRequestData, "from_request", orig_from_request)
        monkeypatch.setattr(envs, "VLLM_TPU_NEWREQ_BLKARR", True)
        assert newreq_blkarr.patch_newreq_blkarr() is True
        # Idempotent on second call.
        assert newreq_blkarr.patch_newreq_blkarr() is True

        req = SimpleNamespace(
            request_id="req-1",
            prompt_token_ids=[1, 2, 3, 4],
            mm_features=[],
            sampling_params=None,
            pooling_params=None,
            num_computed_tokens=0,
            lora_request=None,
            prompt_embeds=None,
            prompt_is_token_ids=None,
            replay_start=0,
        )
        data = NewRequestData.from_request(
            req, ([1, 2, 3], [10, 20]), req.prompt_token_ids
        )
        assert isinstance(data.block_ids, newreq_blkarr.PackedBlockIds)

        rt = pickle.loads(pickle.dumps(data))
        assert isinstance(rt.block_ids, tuple)
        assert all(
            isinstance(g, array.array) and g.typecode == "i" for g in rt.block_ids
        )
        assert [list(g) for g in rt.block_ids] == [[1, 2, 3], [10, 20]]

        mgbt = MultiGroupBlockTable(
            max_num_reqs=4,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            block_sizes=[16, 16],
            max_num_blocks=[8, 8],
            cp_kv_cache_interleave_size=1,
            slot_mapping_modes=[SlotMappingMode.NONE, SlotMappingMode.NONE],
        )
        mgbt.add_row(rt.block_ids, 0)
        assert mgbt[0].get_numpy_array()[0, :3].tolist() == [1, 2, 3]
        assert mgbt[1].get_numpy_array()[0, :2].tolist() == [10, 20]

        # Empty or non-list containers fall back without wrapping.
        empty = NewRequestData.from_request(req, ([], []), req.prompt_token_ids)
        assert type(empty.block_ids) is tuple
        non_list = newreq_blkarr.new_request_data(SimpleNamespace(block_ids=((1, 2),)))
        assert type(non_list.block_ids) is tuple


def test_kv_twin_groups_off_and_on(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_KV_TWIN_GROUPS", raising=False)
    assert kv_twin_groups.patch_kv_cache_manager_for_twins() is None

    @dataclass
    class FakeSpec:
        block_size: int = 16
        head_size: int = 64  # layout field, ignored by _class_key

    class FakeHashMap:
        def insert(self, *args, **kwargs):
            pass

        def pop(self, *args, **kwargs):
            pass

    class FakePool:
        def __init__(self):
            self.next_id = 1
            self.cached_block_hash_to_block = FakeHashMap()

        def get_new_blocks(self, n: int):
            ids = list(range(self.next_id, self.next_id + n))
            self.next_id += n
            return ids

        def free_blocks(self, blocks):
            pass

        def cache_full_blocks(self, *args, **kwargs):
            pass

        def touch(self, *args, **kwargs):
            pass

        def evict_blocks(self, *args, **kwargs):
            pass

        def reset_prefix_cache(self):
            self.cached_block_hash_to_block = FakeHashMap()

    call_log: dict[int, list[str]] = {i: [] for i in range(4)}

    class FakeManager:
        def __init__(self, gid: int, pool: FakePool, block_size: int = 16):
            self.kv_cache_group_id = gid
            self.kv_cache_spec = FakeSpec(block_size=block_size, head_size=64 + gid)
            self.block_pool = pool
            self.req_to_blocks: dict[str, list[int]] = {}

        def remove_skipped_blocks(self, request_id, num_computed_tokens):
            call_log[self.kv_cache_group_id].append("remove_skipped_blocks")

        def get_num_blocks_to_allocate(
            self, request_id, num_tokens, new_computed_blocks
        ):
            call_log[self.kv_cache_group_id].append("get_num_blocks_to_allocate")
            have = len(self.req_to_blocks.get(request_id, ()))
            need = (num_tokens + self.kv_cache_spec.block_size - 1) // (
                self.kv_cache_spec.block_size
            )
            return max(0, need - have)

        def allocate_new_blocks(self, request_id, num_tokens):
            call_log[self.kv_cache_group_id].append("allocate_new_blocks")
            have = len(self.req_to_blocks.get(request_id, ()))
            need = (num_tokens + self.kv_cache_spec.block_size - 1) // (
                self.kv_cache_spec.block_size
            )
            if need <= have:
                return []
            blks = self.block_pool.get_new_blocks(need - have)
            self.req_to_blocks.setdefault(request_id, []).extend(blks)
            return blks

        def cache_blocks(self, request, num_computed_tokens):
            call_log[self.kv_cache_group_id].append("cache_blocks")

    class FakeCoordinator:
        def __init__(self, managers):
            self.single_type_managers = managers

        def remove_skipped_blocks(self, request_id, num_computed_tokens):
            for m in self.single_type_managers:
                m.remove_skipped_blocks(request_id, num_computed_tokens)

        def get_num_blocks_to_allocate(
            self, request_id, num_tokens, new_computed_blocks
        ):
            return sum(
                m.get_num_blocks_to_allocate(
                    request_id, num_tokens, new_computed_blocks
                )
                for m in self.single_type_managers
            )

        def allocate_new_blocks(self, request_id, num_tokens):
            return tuple(
                m.allocate_new_blocks(request_id, num_tokens)
                for m in self.single_type_managers
            )

        def cache_blocks(self, request, num_computed_tokens):
            for m in self.single_type_managers:
                m.cache_blocks(request, num_computed_tokens)

    pool = FakePool()
    managers = [FakeManager(i, pool) for i in range(4)]
    coord = FakeCoordinator(managers)
    tc = kv_twin_groups.install(coord)
    assert len(tc.classes) == 1

    # Need 1 block per group -> total 4; twins skipped for pure read query!
    assert coord.get_num_blocks_to_allocate("r1", 10, ([], [], [], [])) == 4
    assert len(call_log[0]) == 1
    assert all(len(call_log[i]) == 0 for i in range(1, 4))

    # Allocate 1 block -> rep mutates pool, so all 3 twins must also run.
    allocated = coord.allocate_new_blocks("r1", 10)
    assert all(len(g) == 1 for g in allocated)
    assert all(len(m.req_to_blocks["r1"]) == 1 for m in managers)

    # Next decode token still fits in block 0 -> rep does nothing, twins skipped.
    prev_skipped = tc.skipped
    allocated2 = coord.allocate_new_blocks("r1", 11)
    assert allocated2 == ([], [], [], [])
    assert tc.skipped == prev_skipped + 3


def test_kv_twin_groups_real_kv_cache_manager(monkeypatch):
    """Twins on vs off produce identical allocations on a real hybrid KVCacheManager."""
    init_none_hash(sha256)
    block_size = 16

    def _run_trace(enable_twins: bool):
        orig_init = KVCacheManager.__init__
        monkeypatch.setattr(KVCacheManager, "__init__", orig_init)
        monkeypatch.setattr(KVCacheManager, "_tpu_twin_patch", False, raising=False)
        monkeypatch.setattr(envs, "VLLM_TPU_KV_TWIN_GROUPS", enable_twins)
        if enable_twins:
            assert kv_twin_groups.patch_kv_cache_manager_for_twins() is True
        config = KVCacheConfig(
            num_blocks=64,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    [f"full_{i}"],
                    FullAttentionSpec(
                        block_size=block_size,
                        num_kv_heads=2,
                        head_size=64,
                        dtype=torch.bfloat16,
                    ),
                )
                for i in range(3)
            ]
            + [
                KVCacheGroupSpec(
                    [f"swa_{i}"],
                    SlidingWindowSpec(
                        block_size=block_size,
                        num_kv_heads=2,
                        head_size=64,
                        dtype=torch.bfloat16,
                        sliding_window=block_size,
                    ),
                )
                for i in range(2)
            ],
        )
        mgr = KVCacheManager(
            kv_cache_config=config,
            max_model_len=256,
            scheduler_block_size=block_size,
            hash_block_size=block_size,
            enable_caching=True,
        )
        hasher = get_request_block_hasher(block_size, sha256)
        prompt = list(range(32))

        def _snapshot(req_ids: tuple[str, ...]):
            return (
                mgr.block_pool.get_num_free_blocks(),
                {
                    rid: tuple(
                        [b.block_id for b in m.req_to_blocks.get(rid, ())]
                        for m in mgr.coordinator.single_type_managers
                    )
                    for rid in req_ids
                },
            )

        trace: list[object] = []
        # 1. Prefill r1 (2 full blocks)
        r1 = Request(
            "r1",
            list(prompt),
            SamplingParams(max_tokens=32),
            None,
            block_hasher=hasher,
        )
        computed, num_hit = mgr.get_computed_blocks(r1)[:2]
        assert num_hit == 0
        assert mgr.allocate_slots(r1, len(prompt), num_hit, computed) is not None
        r1.num_computed_tokens = len(prompt)
        trace.append(("prefill_r1", _snapshot(("r1",))))

        # 2. Decode r1 across a block boundary + sliding-window skip
        for step in range(20):
            r1.append_output_token_ids(100 + step)
            assert mgr.allocate_slots(r1, 1) is not None
            r1.num_computed_tokens += 1
            trace.append((f"decode_r1_{step}", _snapshot(("r1",))))

        # 3. Prefill r2 sharing r1's 32-token prefix (prefix hit) + decode
        r2 = Request(
            "r2",
            list(prompt) + [200, 201, 202, 203],
            SamplingParams(max_tokens=8),
            None,
            block_hasher=hasher,
        )
        computed2, num_hit2 = mgr.get_computed_blocks(r2)[:2]
        assert num_hit2 > 0
        assert (
            mgr.allocate_slots(
                r2, len(r2.prompt_token_ids) - num_hit2, num_hit2, computed2
            )
            is not None
        )
        r2.num_computed_tokens = len(r2.prompt_token_ids)
        trace.append(("prefill_r2_hit", num_hit2, _snapshot(("r1", "r2"))))

        # 4. Free both requests
        mgr.free(r1)
        mgr.free(r2)
        trace.append(("after_free", _snapshot(("r1", "r2"))))
        return trace, getattr(mgr.coordinator, "_tpu_twins", None)

    off_trace, off_tc = _run_trace(False)
    on_trace, on_tc = _run_trace(True)
    assert off_tc is None
    assert on_tc is not None
    assert len(on_tc.classes) == 2
    assert on_tc.skipped > 0
    assert on_tc.ran > 0
    assert on_trace == off_trace


def test_sched_serial_flags_default_off_and_compile_ignored(monkeypatch):
    for name in (
        "VLLM_TPU_NEWREQ_BLKARR",
        "VLLM_TPU_KV_TWIN_GROUPS",
        "VLLM_TPU_REASONING_COUNT_FAST",
    ):
        monkeypatch.delenv(name, raising=False)
        assert name in envs.environment_variables
        assert name in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_NEWREQ_BLKARR is False
    assert envs.VLLM_TPU_KV_TWIN_GROUPS is False
    assert envs.VLLM_TPU_REASONING_COUNT_FAST is False
