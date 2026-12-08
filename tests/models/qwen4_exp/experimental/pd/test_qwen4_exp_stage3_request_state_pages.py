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
"""Exercise state-page extents through the real connector scheduler methods."""

import dataclasses
import itertools
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from vllm.v1.kv_cache_interface import FullAttentionSpec
from vllm.v1.request import RequestStatus

from tests.distributed.test_tpu_connector import (
    _make_raiden_scheduler,
    _scheduler_output,
)
from tests.models.qwen4_exp.experimental.pd.test_qwen4_exp_pd import cache_groups
from vllm_torchtpu.distributed.kv_transfer import tpu_connector
from vllm_torchtpu.distributed.kv_transfer.tpu_connector import _Stage3TransferGroup
from vllm_torchtpu.models.qwen4_exp.experimental.pd import (
    TransferExtent,
    build_transfer_groups,
)


@pytest.fixture(autouse=True)
def transport(monkeypatch):
    for name, value in {
        "TPU_KV_RESHARD_TRANSPORT": "raiden",
        "TPU_RAIDEN_CONTROLLER_ADDRESS": "prefill-controller.test:27000",
        "TPU_RAIDEN_JOB_NAME": "prefill",
        "TPU_RAIDEN_ENGINE_ID": "producer-engine",
        "TPU_RAIDEN_TRANSFER_PARALLELISM": 1,
    }.items():
        monkeypatch.setenv(name, str(value))


def setup_plan(
    *, producer, state_first=False, tokens=8191, page_tokens=None, pp_size=1
):
    groups = cache_groups()
    if page_tokens is not None:
        # Page the token groups (the attention KV and its compressed keys)
        # at page_tokens.
        groups = [
            dataclasses.replace(
                group,
                kv_cache_spec=dataclasses.replace(
                    group.kv_cache_spec, block_size=page_tokens
                ),
            )
            if isinstance(group.kv_cache_spec, FullAttentionSpec)
            else group
            for group in groups
        ]
    if state_first:
        groups = groups[2:] + groups[:2]
    model_plan = build_transfer_groups(groups)
    scheduler = _make_raiden_scheduler(
        is_producer=producer, block_size=128, pp_size=pp_size
    )
    # Translate the model-owned plan at the boundary; no native admission is
    # implied by this scheduler-only test.
    scheduler._stage3_transfer_groups = tuple(
        _Stage3TransferGroup(
            group.group_index,
            group.block_size,
            request_state=group.extent is TransferExtent.REQUEST_STATE,
        )
        for group in model_plan
    )
    scheduler._stage3_fa_group_index = 0
    pages = []
    offset = 1
    for group in model_plan:
        count = group.page_count(tokens)
        pages.append(list(range(offset, offset + count)))
        offset += count
    req = SimpleNamespace(
        request_id="state-pages",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_prompt_tokens=tokens,
        num_computed_tokens=tokens,
        kv_transfer_params={"_p_side_truncated": True},
    )
    return scheduler, req, pages


@pytest.mark.parametrize("state_first", [False, True])
@pytest.mark.parametrize("tokens", [1, 4, 129, 8191])
def test_producer_publishes_token_pages_and_one_page_per_state(state_first, tokens):
    scheduler, req, pages = setup_plan(
        producer=True, state_first=state_first, tokens=tokens
    )
    assert scheduler._stage3_truncates_prompt()
    delay, params = scheduler.request_finished(req, pages[0], group_block_ids=pages)
    assert delay and params["num_tokens"] == tokens
    send = scheduler.build_connector_meta().reqs_to_send[req.request_id]
    assert send.group_block_ids == pages
    assert send.local_block_ids == pages[0]
    assert send.mamba_state_block_ids is None
    # A repeated finish retains its generation, without issuing a second send.
    again, repeated = scheduler.request_finished(req, pages[0], group_block_ids=pages)
    assert again and repeated == params
    assert not scheduler.build_connector_meta().reqs_to_send


@pytest.mark.parametrize("state_first", [False, True])
def test_consumer_admits_complete_mixed_extent_tables(state_first):
    producer, req, pages = setup_plan(producer=True, state_first=state_first)
    _, params = producer.request_finished(req, pages[0], group_block_ids=pages)
    consumer, dst, _ = setup_plan(producer=False, state_first=state_first)
    dst.kv_transfer_params = params
    blocks = MagicMock()
    blocks.get_block_ids.return_value = pages
    consumer._update_stage3_state_after_alloc(dst, blocks, 8191)
    load = consumer.reqs_to_load[dst.request_id]
    assert load.group_block_ids == pages
    assert load.local_block_ids == pages[0]
    assert load.num_tokens == 8191


@pytest.mark.parametrize("bad_pages", [[], [0], [True], [7, 8], [7, 7]])
def test_bad_state_pages_never_publish_or_load(bad_pages):
    producer, req, pages = setup_plan(producer=True)
    pages[2] = bad_pages
    assert producer.request_finished(req, pages[0], group_block_ids=pages) == (
        False,
        {},
    )
    assert not producer.reqs_to_send
    consumer, dst, _ = setup_plan(producer=False)
    dst.kv_transfer_params = {
        "req_id": "source",
        "uuid": 5,
        "num_tokens": 8191,
        "src_controller_address": "source:27000",
    }
    blocks = MagicMock()
    blocks.get_block_ids.return_value = pages
    with patch.object(consumer, "_fail_load") as failure:
        consumer._update_stage3_state_after_alloc(dst, blocks, 8191)
    failure.assert_called_once()
    assert not consumer.reqs_to_load


@pytest.mark.parametrize("delta", [-1, 1])
def test_producer_rejects_state_at_another_committed_prefix(delta):
    producer, req, pages = setup_plan(producer=True)
    assert producer._stage3_publish_send(
        req,
        pages[0],
        None,
        8191,
        computed_tokens=8191 + delta,
        group_block_ids=pages,
    ) == (False, {})
    assert not producer.reqs_to_send


def test_producer_rejects_missing_group_tables_and_cp():
    producer, req, pages = setup_plan(producer=True)
    assert producer.request_finished(req, pages[0]) == (False, {})
    producer.vllm_config.parallel_config.prefill_context_parallel_size = 2
    assert producer.request_finished(req, pages[0], group_block_ids=pages) == (
        False,
        {},
    )


@pytest.mark.parametrize("external,dcp", [(8190, 1), (8191, 2)])
def test_consumer_rejects_partial_prefix_or_context_sharding(external, dcp):
    producer, req, pages = setup_plan(producer=True)
    _, params = producer.request_finished(req, pages[0], group_block_ids=pages)
    consumer, dst, _ = setup_plan(producer=False)
    dst.kv_transfer_params = params
    consumer.vllm_config.parallel_config.decode_context_parallel_size = dcp
    blocks = MagicMock()
    blocks.get_block_ids.return_value = pages
    with patch.object(consumer, "_fail_load") as failure:
        consumer._update_stage3_state_after_alloc(dst, blocks, external)
    failure.assert_called_once()
    assert not consumer.reqs_to_load


# Qwen3.8-Flash pages its attention KV at 3200 tokens.
FLASH_PAGE_TOKENS = 3200
_PAGES_ERROR = "Stage-3 state-bearing source requires complete valid pages"


def setup_register_ahead(monkeypatch, *, prompt_tokens, state_first=False, clip=True):
    """Builds a PP8 producer over the qwen4 plan and admits one request.

    The request has max_tokens=1 and prompt_tokens tokens, which admission
    truncates for the one-token handoff. Returns the scheduler, the request
    and the finish's group tables (vLLM's get_block_ids_for_computed_tokens
    at the truncated prompt). `clip` sets VLLM_TPU_S3_REGISTER_AHEAD_CLIP.
    """
    monkeypatch.setenv("TPU_RAIDEN_TRANSFER_PARALLELISM", "8")
    monkeypatch.setenv("TPU_RAIDEN_HANDOFF_ALIGN_TOKENS", "1")
    monkeypatch.setenv("VLLM_TPU_S3_REGISTER_AHEAD_CLIP", "1" if clip else "0")
    computed = prompt_tokens - 1
    scheduler, _, pages = setup_plan(
        producer=True,
        state_first=state_first,
        tokens=computed,
        page_tokens=FLASH_PAGE_TOKENS,
        pp_size=8,
    )
    token_ids = list(range(prompt_tokens))
    req = SimpleNamespace(
        request_id="ahead",
        status=RequestStatus.FINISHED_LENGTH_CAPPED,
        num_prompt_tokens=prompt_tokens,
        prompt_token_ids=token_ids,
        _all_token_ids=list(token_ids),
        num_computed_tokens=0,
        kv_transfer_params=None,
        max_tokens=1,
        resumable=False,
    )
    assert scheduler._stage3_register_ahead_enabled()
    scheduler.on_new_request(req)
    assert req.num_prompt_tokens == computed
    scheduler.update_state_after_alloc(req, MagicMock(), 0)
    return scheduler, req, pages


def lookahead_tables(scheduler, pages, computed, lookahead=1):
    """Builds the scheduler's group tables with lookahead slots reserved.

    The request has `computed` tokens and `lookahead` slots past them (an MTP
    drafter's): a token group holds the pages those slots need, a
    request-state group its own table.
    """
    fresh = itertools.count(max(max(ids) for ids in pages) + 1)
    tables = []
    for group, ids in zip(scheduler._stage3_transfer_groups, pages):
        if group.request_state:
            tables.append(list(ids))
            continue
        need = -(-(computed + lookahead) // group.page_tokens)
        tables.append(list(ids) + [next(fresh) for _ in range(need - len(ids))])
    return tables


@pytest.mark.parametrize("state_first", [False, True])
@pytest.mark.parametrize("pages_k", [1, 27, 65])
@pytest.mark.parametrize("past_page", [1, 1601])
def test_register_ahead_clips_token_tables_to_the_computed_prompt(
    monkeypatch, state_first, pages_k, past_page
):
    # past_page=1: k*3200+1 tokens truncate to k*3200 (k pages), and the
    # lookahead slot opens page k+1. past_page=1601: the slot shares the last
    # computed page, and the table needs no clip.
    prompt_tokens = pages_k * FLASH_PAGE_TOKENS + past_page
    computed = prompt_tokens - 1
    scheduler, req, pages = setup_register_ahead(
        monkeypatch, prompt_tokens=prompt_tokens, state_first=state_first
    )
    tables = lookahead_tables(scheduler, pages, computed)
    token_groups = [
        index
        for index, group in enumerate(scheduler._stage3_transfer_groups)
        if not group.request_state
    ]
    extra = 1 if past_page == 1 else 0
    assert [len(tables[i]) - len(pages[i]) for i in token_groups] == [extra] * 2
    with patch.object(tpu_connector.logger, "error") as error:
        meta = scheduler.build_connector_meta(
            _scheduler_output(
                new_reqs=[(req.request_id, tables, 0)],
                num_scheduled_tokens={req.request_id: computed},
            )
        )
    assert not [c for c in error.call_args_list if _PAGES_ERROR in c.args[0]]
    send = meta.reqs_to_send[req.request_id]
    assert send.registered_ahead is True
    assert send.num_tokens == computed
    assert send.group_block_ids == pages
    assert send.local_block_ids == pages[0]
    # The stored tables keep the lookahead pages the workers also hold.
    assert scheduler._stage3_block_tables[req.request_id] == tables

    # The finish gets vLLM's clipped tables and adopts the published uuid.
    req.num_computed_tokens = computed
    delay, params = scheduler.request_finished(req, pages[0], group_block_ids=pages)
    finish_meta = scheduler.build_connector_meta()
    assert delay and params["uuid"] == send.uuid
    assert params["num_tokens"] == computed
    assert finish_meta.reqs_to_send == {}
    assert finish_meta.reqs_to_release == {}


@pytest.mark.parametrize("state_first", [False, True])
def test_register_ahead_still_refuses_a_token_table_short_of_the_prompt(
    monkeypatch, state_first
):
    pages_k = 27
    prompt_tokens = pages_k * FLASH_PAGE_TOKENS + 1
    computed = prompt_tokens - 1
    scheduler, req, pages = setup_register_ahead(
        monkeypatch, prompt_tokens=prompt_tokens, state_first=state_first
    )
    tables = lookahead_tables(scheduler, pages, computed)
    short = next(
        index
        for index, group in enumerate(scheduler._stage3_transfer_groups)
        if not group.request_state
    )
    tables[short] = pages[short][: pages_k - 1]
    with patch.object(tpu_connector.logger, "error") as error:
        meta = scheduler.build_connector_meta(
            _scheduler_output(
                new_reqs=[(req.request_id, tables, 0)],
                num_scheduled_tokens={req.request_id: computed},
            )
        )
    refusals = [c for c in error.call_args_list if _PAGES_ERROR in c.args[0]]
    assert len(refusals) == 1
    _, req_id, group_index, logged_pages = refusals[0].args
    assert req_id == req.request_id
    assert group_index == scheduler._stage3_transfer_groups[short].cache_group_index
    assert logged_pages == tuple(pages[short][: pages_k - 1])
    assert meta.reqs_to_send == {}
    assert scheduler._stage3_early_sends == {}


def test_register_ahead_without_the_clip_refuses_the_lookahead_page(monkeypatch):
    # VLLM_TPU_S3_REGISTER_AHEAD_CLIP off: the boundary prompt's token tables
    # carry the lookahead page, and the send is refused as before.
    pages_k = 27
    prompt_tokens = pages_k * FLASH_PAGE_TOKENS + 1
    computed = prompt_tokens - 1
    scheduler, req, pages = setup_register_ahead(
        monkeypatch, prompt_tokens=prompt_tokens, clip=False
    )
    tables = lookahead_tables(scheduler, pages, computed)
    with patch.object(tpu_connector.logger, "error") as error:
        meta = scheduler.build_connector_meta(
            _scheduler_output(
                new_reqs=[(req.request_id, tables, 0)],
                num_scheduled_tokens={req.request_id: computed},
            )
        )
    assert [c for c in error.call_args_list if _PAGES_ERROR in c.args[0]]
    assert meta.reqs_to_send == {}
    assert scheduler._stage3_early_sends == {}
