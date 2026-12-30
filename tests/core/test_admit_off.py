# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the tpu-inference project
"""A request admitted while the engine core waits gets the blocks and the load
that the next schedule() would have given it."""

from unittest.mock import MagicMock

import pytest
from test_prefix_swa_tail import (  # noqa: F401
    make_request,
    make_scheduler,
    none_hash,
    same_step,
    tokens,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

from vllm_torchtpu.core import admit_off

pytestmark = pytest.mark.cpu_test

PROMPT = tokens(1, 1500)


def admissions(scheduler, in_wait):
    """What a request, and one with its prefix that arrives right after the
    step that first runs it, were given."""
    connector = scheduler.connector = MagicMock(spec=KVConnectorBase_V1)
    connector.get_num_new_matched_tokens.side_effect = lambda request, local: (
        request.num_tokens - 1 - local,
        True,
    )
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    connector.has_pending_block_frees.return_value = False
    given = {}
    # Called again, with no tokens to load, once a load is in.
    connector.update_state_after_alloc.side_effect = lambda request, blocks, external: (
        given.setdefault(request.request_id, [blocks.get_block_ids(), external])
    )

    def admit(request):
        scheduler.add_request(request)
        if in_wait:
            assert admit_off.admit_one(scheduler, request)
        scheduler.schedule()
        given[request.request_id] += [request.status, request.num_computed_tokens]

    admit(make_request("first", PROMPT))
    scheduler.finished_recving_kv_req_ids.add("first")
    assert "first" in scheduler.schedule().num_scheduled_tokens
    admit(make_request("sibling", PROMPT + tokens(2, 700)))
    return given


def test_admission_in_the_wait_is_the_next_schedules(
    tmp_path,
    monkeypatch,
    same_step,  # noqa: F811
):
    in_schedule, in_wait = (
        admissions(make_scheduler(tmp_path, monkeypatch, budget=2048), off)
        for off in (False, True)
    )
    assert in_wait == in_schedule
    # The sibling found the prefix in the cache: it loads less than the prefix.
    assert in_wait["sibling"][1] < len(PROMPT)


def test_a_load_starts_while_every_row_is_busy(tmp_path, monkeypatch, same_step):  # noqa: F811
    scheduler = make_scheduler(tmp_path, monkeypatch, budget=2048)
    connector = scheduler.connector = MagicMock(spec=KVConnectorBase_V1)
    connector.get_num_new_matched_tokens.side_effect = lambda request, local: (
        request.num_tokens - 1 - local,
        True,
    )
    connector.get_loaded_kv_cache_group_ids.return_value = ()
    connector.has_pending_block_frees.return_value = False
    scheduler.max_num_active_reqs = 1

    def load(name, prompt):
        request = make_request(name, prompt)
        request.kv_transfer_params = {"remote_host": "prefill"}
        scheduler.add_request(request)
        assert admit_off.ineligible(scheduler, request) is None
        assert admit_off.admit_one(scheduler, request)
        scheduler.finished_recving_kv_req_ids.add(name)
        return request

    load("running", PROMPT)
    assert "running" in scheduler.schedule().num_scheduled_tokens
    load("next", tokens(3, 1500))
    assert "next" not in scheduler.schedule().num_scheduled_tokens
    scheduler.max_num_active_reqs = 2  # a row frees
    assert "next" in scheduler.schedule().num_scheduled_tokens
