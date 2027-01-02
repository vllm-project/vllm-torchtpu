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
"""NixlConnector host-buffer save metadata under chunked prefill, before and after
the TPU patch, on vLLM's own scheduler class."""

from types import SimpleNamespace

import pytest
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
    NixlBaseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
)

from vllm_torchtpu.distributed.kv_transfer import nixl_host_buffer_save

UPSTREAM_BUILD_SAVE_META = NixlBaseConnectorScheduler._build_save_meta


def _config(kv_connector: str | None, *children: str) -> SimpleNamespace:
    connectors = [{"kv_connector": child} for child in children]
    kv_transfer_config = kv_connector and SimpleNamespace(
        kv_connector=kv_connector, kv_connector_extra_config={"connectors": connectors}
    )
    return SimpleNamespace(kv_transfer_config=kv_transfer_config)


@pytest.fixture(params=[("NixlConnector",), ("TPUMultiConnector", "NixlConnector")])
def patched(monkeypatch, request):
    # Restores upstream's method after the test.
    monkeypatch.setattr(
        NixlBaseConnectorScheduler, "_build_save_meta", UPSTREAM_BUILD_SAVE_META
    )
    assert (
        nixl_host_buffer_save.patch_nixl_host_buffer_save(_config(*request.param))
        is None
    )
    assert (
        NixlBaseConnectorScheduler._build_save_meta
        is nixl_host_buffer_save._build_save_meta
    )


def _scheduler(
    prompt_tokens: int,
) -> tuple[NixlBaseConnectorScheduler, SimpleNamespace]:
    scheduler = object.__new__(NixlBaseConnectorScheduler)
    scheduler.kv_cache_config = SimpleNamespace(
        select_transfer_block_ids=lambda ids: ids
    )
    scheduler._is_hma_required = False
    req = SimpleNamespace(
        num_computed_tokens=0, num_prompt_tokens=prompt_tokens, kv_transfer_params={}
    )
    scheduler._reqs_need_save = {"r": req}
    return scheduler, req


def _step(scheduler, req, num_tokens: int, blocks: list[int] | None, new: bool):
    """Schedules num_tokens of the prefill; returns the blocks saved this step."""
    new_reqs = [SimpleNamespace(req_id="r", block_ids=(blocks,))] if new else []
    cached = SimpleNamespace(
        req_ids=[] if new else ["r"],
        new_block_ids=[] if new else [None if blocks is None else (blocks,)],
    )
    output = SimpleNamespace(
        scheduled_new_reqs=new_reqs,
        scheduled_cached_reqs=cached,
        num_scheduled_tokens={"r": num_tokens},
    )
    meta = NixlConnectorMetadata()
    scheduler._build_save_meta(meta, output)
    req.num_computed_tokens += num_tokens
    saved = meta.reqs_to_save.get("r")
    return None if saved is None else list(saved.local_block_ids[0])


def test_upstream_saves_a_half_filled_block_and_skips_the_completing_step():
    # Block size 4, an 8-token prompt in chunks of 6 and 2: the first chunk half
    # fills block 2, and the second completes the prefill without a new block.
    scheduler, req = _scheduler(prompt_tokens=8)
    assert _step(scheduler, req, 6, [1, 2], new=True) == [1, 2]
    assert _step(scheduler, req, 2, None, new=False) is None
    # Block 2 went out half filled, and nothing will save it again.
    assert "r" in scheduler._reqs_need_save


def test_patched_saves_the_whole_table_once_on_the_completing_step(patched):
    scheduler, req = _scheduler(prompt_tokens=8)
    assert _step(scheduler, req, 6, [1, 2], new=True) is None
    assert _step(scheduler, req, 2, None, new=False) == [1, 2]
    assert "r" not in scheduler._reqs_need_save
    assert scheduler._tpu_save_block_ids == {}
    # Decode steps keep scheduling the request, which no longer waits to save.
    assert _step(scheduler, req, 1, [3], new=False) is None
    assert scheduler._tpu_save_block_ids == {}


def test_patched_accumulates_new_blocks_and_takes_a_resumed_full_table(patched):
    scheduler, req = _scheduler(prompt_tokens=12)
    assert _step(scheduler, req, 4, [1], new=True) is None
    assert _step(scheduler, req, 4, [2], new=False) is None
    assert scheduler._tpu_save_block_ids == {"r": [[1, 2]]}
    # Preempted and resumed: the scheduler resends the whole (new) table.
    req.num_computed_tokens = 0
    assert _step(scheduler, req, 8, [7, 8], new=True) is None
    assert _step(scheduler, req, 4, [9], new=False) == [7, 8, 9]


def test_patched_forgets_requests_aborted_mid_prefill(patched):
    scheduler, req = _scheduler(prompt_tokens=8)
    assert _step(scheduler, req, 4, [1], new=True) is None
    scheduler._reqs_need_save.clear()  # what request_finished does on abort
    scheduler._build_save_meta(
        NixlConnectorMetadata(),
        SimpleNamespace(
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
            num_scheduled_tokens={},
        ),
    )
    assert scheduler._tpu_save_block_ids == {}


@pytest.mark.parametrize(
    "names", [(None,), ("TPURaidenConnector",), ("TPUMultiConnector", "TPUConnector")]
)
def test_patch_leaves_other_connectors_alone(monkeypatch, names):
    monkeypatch.setattr(
        NixlBaseConnectorScheduler, "_build_save_meta", UPSTREAM_BUILD_SAVE_META
    )
    assert nixl_host_buffer_save.patch_nixl_host_buffer_save(_config(*names)) is None
    assert NixlBaseConnectorScheduler._build_save_meta is UPSTREAM_BUILD_SAVE_META


def test_patch_is_a_no_op_in_stages_without_a_config(monkeypatch):
    monkeypatch.setattr(
        NixlBaseConnectorScheduler, "_build_save_meta", UPSTREAM_BUILD_SAVE_META
    )
    assert nixl_host_buffer_save.patch_nixl_host_buffer_save(None) is None
    assert NixlBaseConnectorScheduler._build_save_meta is UPSTREAM_BUILD_SAVE_META


def test_patch_refuses_an_upstream_it_was_not_written_for(monkeypatch):
    monkeypatch.setattr(
        NixlBaseConnectorScheduler, "_build_save_meta", UPSTREAM_BUILD_SAVE_META
    )
    monkeypatch.setattr(nixl_host_buffer_save, "BUILD_SAVE_META_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="remove the patch"):
        nixl_host_buffer_save.patch_nixl_host_buffer_save(_config("NixlConnector"))
    assert NixlBaseConnectorScheduler._build_save_meta is UPSTREAM_BUILD_SAVE_META
