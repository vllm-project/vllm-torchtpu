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
"""CPU unit tests for VLLM_TPU_KV_TWIN_GROUPS (core/kv_twin_groups.py).

The twin case is hhb -dev b00bb023e1's test_kv_twin_groups_off_and_on
(tests/runner/test_oxpd_host_opts.py) verbatim; the flag test is that file's
test_all_four_flags_default_off_and_compile_ignored restricted to this key.
"""

from __future__ import annotations

from dataclasses import dataclass

from vllm_torchtpu import envs
from vllm_torchtpu.compilation import tpu_compiler
from vllm_torchtpu.core import kv_twin_groups


def test_flag_default_off_and_compile_ignored(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_KV_TWIN_GROUPS", raising=False)
    assert "VLLM_TPU_KV_TWIN_GROUPS" in tpu_compiler._TPU_COMPILE_ENV_IGNORED
    assert envs.VLLM_TPU_KV_TWIN_GROUPS is False


def test_kv_twin_groups_off_and_on(monkeypatch):
    monkeypatch.delenv("VLLM_TPU_KV_TWIN_GROUPS", raising=False)
    assert kv_twin_groups.patch_kv_cache_manager_for_twins() is None

    @dataclass
    class FakeSpec:
        block_size: int = 16
        head_size: int = 64  # layout field, ignored by _class_key

    class FakePool:
        def __init__(self):
            self.next_id = 1

        def get_new_blocks(self, n: int):
            ids = list(range(self.next_id, self.next_id + n))
            self.next_id += n
            return ids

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

