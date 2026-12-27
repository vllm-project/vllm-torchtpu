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
"""A chunk stored by the per-block write-back's ahead-of-window path is found
by the next turn's host lookup, under the PP8 prefill geometry (DCP 1,
128-token scheduler blocks, 8 ranks) and the TP8 control (DCP 8, 1024-token
scheduler blocks, 8 ranks).

Store keys come from the base scheduler's `update_offload_keys`, lookup keys
from `_prefix_offload_keys`; both are `make_offload_key(block_hash,
group_idx)` built in the scheduler process, and the namespace is added by the
one scheduler-side manager. No pipeline stage or rank enters a key."""

import collections

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler import (
    RequestOffloadState,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_offload.base import LookupResult
from vllm.v1.request import Request

from tests.offload.test_raiden_lru_refresh import _bare_scheduler
from tests.offload.test_raiden_store_offload import (
    FakeKVCacheStore,
    _ctx,
    make_manager,
    sub_hashes,
)
from vllm_torchtpu.offload.raiden_connector import WriteBackPolicy

# (scheduler block tokens, world size): PP8 x TP1 x DCP1 and TP8 x DCP8.
CONFIGS = {"pp8": (128, 8), "tp8": (1024, 8)}
NAMESPACE = b"N" * 16


def _group(tokens_per_block):
    return SimpleNamespace(
        group_idx=0,
        is_eagle_group=False,
        tokens_per_block=tokens_per_block,
        tokens_per_chunk=tokens_per_block,
        hashes_per_chunk=1,
        sliding_window_size_in_chunks=None,
    )


def _request(req_id, prompt, block_tokens):
    params = SamplingParams(max_tokens=1, ignore_eos=True)
    params.update_from_generation_config({}, 2)
    hasher = get_request_block_hasher(block_tokens, sha256)
    return Request(req_id, prompt, params, None, block_hasher=hasher)


def _store_keys(group, req):
    """The base scheduler's keys for `req` (offloading/scheduler.py:414)."""
    gs = SimpleNamespace(offload_keys=[])
    state = SimpleNamespace(
        config=SimpleNamespace(kv_group_configs=[group]),
        group_states=[gs],
        req=req,
        req_context=SimpleNamespace(set_offload_key_position=lambda *a: None),
    )
    RequestOffloadState.update_offload_keys(state)
    return gs.offload_keys


def _scheduler(group, manager, num_blocks):
    s = _bare_scheduler([group])
    s._raiden_manager = manager
    s.config.blocks_per_chunk = 1
    s.config.offload_prompt_only = True
    # PP8 s2 profile: window 2 blocks, ahead factor 4: everything past the
    # window is stored ahead.
    s._write_back = WriteBackPolicy(
        window_blocks=2, granularity="block", store_ahead_factor=4
    )
    s._contiguous_alloc_scan_factor = 1
    s._flush_real_reuse = False
    s._wb_drop_covered = False
    s._offload_stats = False
    s._fence_pending = {}
    s._wb_blocks = collections.OrderedDict()
    s._wb_owners = {}
    s._wb_ahead_resident = set()
    s._maybe_log_write_back = lambda: None
    s._touch_on_flush = MagicMock()
    s.manager = MagicMock()
    pool = BlockPool(
        num_gpu_blocks=num_blocks, enable_caching=True, hash_block_size=16
    )
    s.attach_block_pool(pool)
    return s


def _step(s):
    out = SimpleNamespace(
        finished_req_ids=set(), num_scheduled_tokens={}, scheduled_new_reqs=[]
    )
    with (
        patch(
            "vllm_torchtpu.offload.raiden_connector._allocated_block_ids",
            return_value=set(),
        ),
        patch(
            "vllm_torchtpu.offload.raiden_connector.dataclasses.replace",
            side_effect=lambda o, **kw: SimpleNamespace(**{**vars(o), **kw}),
        ),
    ):
        s._write_back_output_blocks(out)


@pytest.mark.parametrize("name", sorted(CONFIGS))
def test_ahead_of_window_store_is_found_by_next_turn_lookup(name):
    block_tokens, world_size = CONFIGS[name]
    init_none_hash(sha256)
    group = _group(block_tokens)
    n_blocks = 6
    turn1 = list(range(7, 7 + n_blocks * block_tokens + 50))
    turn2 = turn1 + [3] * (2 * block_tokens)
    r1 = _request("turn1", turn1, block_tokens)
    r2 = _request("turn2", turn2, block_tokens)

    # Same tokens, same hash chain: block 0 and every parent link match.
    assert r1.block_hashes[0] == r2.block_hashes[0]
    assert r2.block_hashes[:n_blocks] == r1.block_hashes

    store = FakeKVCacheStore()
    manager = make_manager(
        store,
        device_block_size_factor=1,
        num_blocks=64,
        world_size=world_size,
        key_namespace=NAMESPACE,
    )
    manager.enable_loss_trace()
    s = _scheduler(group, manager, num_blocks=16)

    # Turn 1 finishes and is held on blocks 1..6 (free-queue order).
    keys1 = _store_keys(group, r1)
    assert len(keys1) == n_blocks
    gs = SimpleNamespace(
        next_stored_chunk_idx=0, offload_keys=keys1, block_ids=list(range(1, 7))
    )
    s._req_status["turn1"] = SimpleNamespace(
        req=SimpleNamespace(num_prompt_tokens=len(turn1)),
        req_context=object(),
        group_states=[gs],
        transfer_jobs=set(),
    )
    assert s._wb_register("turn1")
    _step(s)
    allowed = s._wb_allowed["turn1"]
    assert allowed == set(keys1)  # 2 window + 4 ahead

    # The base offers them, the store lands (prepare -> save -> poll).
    out = manager.prepare_store(sorted(allowed, key=keys1.index), _ctx("turn1"))
    assert out is not None and out.keys_to_store == keys1
    manager.submit_store_job(1, out.keys_to_store, list(range(1, 7)))
    for key in keys1:
        assert manager._sub_hashes(key) == sub_hashes(key, 1, NAMESPACE)
        store.complete_save(manager._sub_hashes(key))
    manager.poll_finished_jobs()

    # Turn 2 hits 1 block locally, the rest of turn 1's chain is on the host.
    found = s._prefix_offload_keys(r2, block_tokens)
    assert found is not None
    tokens_per_chunk, lookup_keys = found
    assert tokens_per_chunk == block_tokens
    assert lookup_keys[: n_blocks - 1] == keys1[1:]
    for key in lookup_keys[: n_blocks - 1]:
        assert manager.lookup(key, _ctx("turn2")) == LookupResult.HIT
        assert manager.explain_missing(key)[0] == "stored"
    # Past turn 1: a key no store offered.
    assert manager.lookup(lookup_keys[n_blocks - 1], _ctx("turn2")) == (
        LookupResult.MISS
    )
    assert manager.explain_missing(lookup_keys[n_blocks - 1])[0] == "never"
