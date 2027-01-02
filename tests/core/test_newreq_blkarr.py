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
"""CPU unit tests for packed NewRequestData.block_ids (core/newreq_blkarr.py)."""

from __future__ import annotations

import array
import copy
import pickle
from types import SimpleNamespace

import pytest
import torch
from vllm.v1.core.sched.output import NewRequestData

from vllm_torchtpu.additional_config_sections import NEWREQ_BLKARR_KEY
from vllm_torchtpu.core import newreq_blkarr
from vllm_torchtpu.runner.kernel_block_table import KernelBlockTable
from vllm_torchtpu.runner.utils import HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
from vllm_torchtpu.runner.vllm_v1.worker.block_table import (
    BlockTable,
    MultiGroupBlockTable,
    SlotMappingMode,
)


def _make_vllm_config(enabled: bool | object | None = None) -> SimpleNamespace:
    if enabled is None:
        return SimpleNamespace(additional_config={})
    return SimpleNamespace(additional_config={NEWREQ_BLKARR_KEY: enabled})


class TestNewreqBlkarr:
    def test_vllm_from_request_sha256_match(self):
        from_req = NewRequestData.__dict__["from_request"].__func__
        assert (
            newreq_blkarr.source_sha256(from_req) == newreq_blkarr.FROM_REQUEST_SHA256
        )

    def test_packed_block_ids_roundtrip_fallback_and_block_table_compat(
        self, monkeypatch
    ):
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

        # Worker-side KernelBlockTable.append_row splits unpacked array rows.
        base_bt = BlockTable(
            block_size=32,
            max_num_reqs=4,
            max_num_blocks_per_req=8,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            cp_kv_cache_interleave_size=1,
            slot_mapping_mode=SlotMappingMode.NONE,
        )
        kbt = KernelBlockTable.from_block_table(base_bt, kernel_block_size=16)
        kbt.append_row(unpacked[0], 0)
        assert kbt.get_numpy_array()[0, :8].tolist() == [2, 3, 4, 5, 6, 7, 8, 9]

        unpacked[0].extend([99])
        assert list(unpacked[0]) == [1, 2, 3, 4, 99]

        # Overflow falls back cleanly to plain tuple of lists and logs once
        # with string-only arguments (never pinning raw exception instances).
        warnings: list[tuple[str, tuple[object, ...]]] = []
        monkeypatch.setattr(
            newreq_blkarr.logger,
            "warning_once",
            lambda msg, *args: warnings.append((msg, args)),
        )
        overflow = newreq_blkarr.PackedBlockIds(([1 << 40],))
        rt = pickle.loads(pickle.dumps(overflow))
        assert type(rt) is tuple and type(rt[0]) is list
        assert rt == ([1 << 40],)

        # Non-int element and emptied lists fall back cleanly to plain tuple of lists.
        non_int = newreq_blkarr.PackedBlockIds((["bad"],))
        rt_non_int = pickle.loads(pickle.dumps(non_int))
        assert type(rt_non_int) is tuple and rt_non_int == (["bad"],)

        assert len(warnings) == 2
        for (msg, args), exc_name in zip(warnings, ("OverflowError", "TypeError")):
            assert "%s" in msg
            assert args[0] == NEWREQ_BLKARR_KEY
            assert args[1] == exc_name
            assert all(type(a) is str for a in args)

        live = ([1, 2],)
        emptied = newreq_blkarr.PackedBlockIds(live)
        live[0].clear()
        rt_empty = pickle.loads(pickle.dumps(emptied))
        assert type(rt_empty) is tuple and rt_empty == ([],)

        # Shallow copy returns self; deepcopy duplicates inner lists.
        orig_packed = newreq_blkarr.PackedBlockIds(([5, 6], [7]))
        assert copy.copy(orig_packed) is orig_packed
        deep = copy.deepcopy(orig_packed)
        assert isinstance(deep, newreq_blkarr.PackedBlockIds)
        assert deep == orig_packed and deep[0] is not orig_packed[0]

    def test_patch_newreq_blkarr_refuses_sha256_mismatch(self, monkeypatch):
        orig_from_request = NewRequestData.__dict__["from_request"]
        monkeypatch.setattr(NewRequestData, "from_request", orig_from_request)
        monkeypatch.setattr(newreq_blkarr, "FROM_REQUEST_SHA256", "0" * 64)
        with pytest.raises(RuntimeError, match="tpu_newreq_blkarr refused"):
            newreq_blkarr.patch_newreq_blkarr(_make_vllm_config(True))
        assert NewRequestData.__dict__["from_request"] is orig_from_request

    def test_patch_newreq_blkarr_from_request_and_fallbacks(self, monkeypatch):
        assert newreq_blkarr.patch_newreq_blkarr(None) is None
        assert newreq_blkarr.patch_newreq_blkarr(_make_vllm_config(False)) is None

        orig_from_request = NewRequestData.__dict__["from_request"]
        monkeypatch.setattr(NewRequestData, "from_request", orig_from_request)
        assert newreq_blkarr.patch_newreq_blkarr(_make_vllm_config(True)) is True
        # Idempotent on second call.
        assert newreq_blkarr.patch_newreq_blkarr(_make_vllm_config(True)) is True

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

        # Long row (>= 256 IDs) exercises NewRequestData.__setstate__ ->
        # untrack_long_lists on array('i') rows and MultiGroupBlockTable.add_row.
        long_group = list(range(300))
        long_data = NewRequestData.from_request(
            req, (long_group, [10, 20]), req.prompt_token_ids
        )
        assert isinstance(long_data.block_ids, newreq_blkarr.PackedBlockIds)
        long_rt = pickle.loads(pickle.dumps(long_data))
        assert isinstance(long_rt.block_ids, tuple)
        assert all(
            isinstance(g, array.array) and g.typecode == "i" for g in long_rt.block_ids
        )
        assert list(long_rt.block_ids[0]) == long_group
        assert list(long_rt.block_ids[1]) == [10, 20]

        long_mgbt = MultiGroupBlockTable(
            max_num_reqs=4,
            max_num_batched_tokens=64,
            pin_memory=False,
            device=torch.device("cpu"),
            block_sizes=[16, 16],
            max_num_blocks=[300, 8],
            cp_kv_cache_interleave_size=1,
            slot_mapping_modes=[SlotMappingMode.NONE, SlotMappingMode.NONE],
        )
        long_mgbt.add_row(long_rt.block_ids, 0)
        assert long_mgbt[0].get_numpy_array()[0, :300].tolist() == long_group
        assert long_mgbt[1].get_numpy_array()[0, :2].tolist() == [10, 20]

        # Empty or non-list containers fall back without wrapping.
        empty = NewRequestData.from_request(req, ([], []), req.prompt_token_ids)
        assert type(empty.block_ids) is tuple
        non_list = newreq_blkarr.new_request_data(SimpleNamespace(block_ids=((1, 2),)))
        assert type(non_list.block_ids) is tuple

    def test_additional_config_flag(self):
        assert NEWREQ_BLKARR_KEY in HASH_IGNORED_ADDITIONAL_CONFIG_KEYS
        assert newreq_blkarr.enabled(_make_vllm_config(False)) is False
        assert newreq_blkarr.enabled(_make_vllm_config(True)) is True
