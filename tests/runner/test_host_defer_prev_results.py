# SPDX-License-Identifier: Apache-2.0
"""TPU_HOST_DEFER_PREV_RESULTS: under async scheduling sample_tokens runs
_modify_prev_results (the wait on the previous step's sampled-token copy and
the rollback of its placeholders) after the draft propose and the KV-transfer
poll, and still before this step's placeholders are appended."""
from unittest.mock import patch

import pytest
import torch

from tests.runner.test_tpu_runner_kv_connector_lifecycle import (
    _fake_runner,
    _host_copy,
    _recording_connector,
)
from vllm_torchtpu import envs
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState


def _events(defer: bool, is_async: bool, verify: bool, with_connector: bool):
    events: list[str] = []

    def propose(**_kwargs):
        events.append("draft")
        return torch.tensor([[8]]) if is_async else None

    runner = _fake_runner("mtp", is_async, verify, propose)
    runner._modify_prev_results = lambda: events.append("prev")

    def placeholder(*_args):
        events.append("placeholder")
        return {"r0": 0}

    runner._update_placeholder = placeholder
    # The shared fake predates sample_tokens' wrapper around _sample_tokens.
    runner._sample_tokens = TPUModelRunner._sample_tokens.__get__(runner)
    runner._token_copy_handoff = None
    connector = _recording_connector(events)
    with (
        patch.object(envs, "TPU_HOST_DEFER_PREV_RESULTS", defer),
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group",
            return_value=with_connector,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch.object(
            AsyncTPUCopyState,
            "from_device_chunks",
            side_effect=lambda c, n, spec_logprobs=None, handoff=None: _host_copy(
                c, n, spec_logprobs
            ),
        ),
    ):
        output = TPUModelRunner.sample_tokens(runner, None)
    if is_async:
        output = output.get_output()
    assert output.sampled_token_ids == [[7]]
    return events


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("with_connector", [False, True])
def test_defer_moves_prev_results_after_propose_and_kv_poll(verify, with_connector):
    kv = ["save", "poll", "clear"] if with_connector else []
    deferred = _events(True, True, verify, with_connector)
    assert deferred == ["draft", *kv, "prev", "placeholder"]
    # Negative control: the default order waits before the propose.
    default = _events(False, True, verify, with_connector)
    assert default == ["prev", "draft", *kv, "placeholder"]
    assert default != deferred


@pytest.mark.parametrize("defer", [False, True])
def test_sync_scheduling_never_calls_prev_results(defer):
    events = _events(defer, False, True, True)
    assert "prev" not in events and "placeholder" not in events
    assert events == ["draft", "save", "poll", "clear"]
