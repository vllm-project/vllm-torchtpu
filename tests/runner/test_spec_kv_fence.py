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

"""The sampled-token copy of a Stage-3 KV producer with a drafter is fenced
behind every KV write of the step, so a consumer that pulls on the first
token (the producer registered its blocks ahead of the finish) never reads
deferred draft KV writes."""

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState


class _FakeEvent:
    created: list["_FakeEvent"] = []

    def __init__(self):
        self.recorded = False
        self.synchronized = False
        _FakeEvent.created.append(self)

    def record(self):
        self.recorded = True

    def synchronize(self):
        self.synchronized = True


def test_fence_pending_device_work_rearms_ready_event(monkeypatch):
    _FakeEvent.created.clear()
    # torch_tpu registers torch.tpu only on a host with TPU chips; stub the
    # whole namespace so the test also runs on the CPU-only CI pod.
    monkeypatch.setattr(torch, "tpu", SimpleNamespace(Event=_FakeEvent), raising=False)
    first = _FakeEvent()
    first.record()
    state = AsyncTPUCopyState(
        chunks_cpu=[torch.zeros(2, dtype=torch.int32)],
        chunk_real_lens=[1],
        copy_ready_event=first,
        chunks_tpu=[torch.zeros(2, dtype=torch.int32)],
    )
    state.fence_pending_device_work()
    fence = state.copy_ready_event
    assert fence is not first
    assert fence is _FakeEvent.created[-1]
    assert fence.recorded
    state.wait()
    assert fence.synchronized
    assert not first.synchronized
    assert state.completed
    assert state.chunks_tpu is None


_CONNECTOR = "vllm_torchtpu.distributed.kv_transfer.tpu_connector"


def _runner(*, producer: bool, method: str | None, pp_size: int = 1) -> TPUModelRunner:
    runner = object.__new__(TPUModelRunner)
    runner.speculative_config = (
        SimpleNamespace(
            use_eagle=lambda: method in ("eagle", "eagle3", "mtp"), method=method
        )
        if method
        else None
    )
    runner.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=producer),
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    runner._pp_is_last = True
    return runner


def test_fence_applies_to_producers_with_a_device_drafter_only():
    assert _runner(producer=True, method="mtp")._fence_spec_kv_under_token_copy
    assert _runner(producer=True, method="eagle3")._fence_spec_kv_under_token_copy
    assert _runner(producer=True, method="dflash")._fence_spec_kv_under_token_copy
    assert not _runner(producer=True, method="ngram")._fence_spec_kv_under_token_copy
    assert not _runner(producer=True, method=None)._fence_spec_kv_under_token_copy
    assert not _runner(producer=False, method="mtp")._fence_spec_kv_under_token_copy
    runner = _runner(producer=True, method="mtp")
    runner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    assert not runner._fence_spec_kv_under_token_copy
    # Stages before the last hand their hidden states on and never draft.
    runner = _runner(producer=True, method="mtp")
    runner._pp_is_last = False
    assert not runner._fence_spec_kv_under_token_copy


def test_fence_follows_the_register_ahead_flag():
    runner = _runner(producer=True, method="mtp")
    with patch(
        "vllm_torchtpu.runner.tpu_runner.dist_utils.get_stage3_register_ahead_enabled",
        return_value=False,
    ):
        assert not runner._fence_spec_kv_under_token_copy
    assert runner._fence_spec_kv_under_token_copy


# Each producer family stage3_register_ahead_enabled decides for: the
# connector gates it patches on and its pipeline size.
_FAMILIES = {
    "pcp_tp_dp": ((), 1),
    "pp": ((), 4),
    "glm_tp_dcp": (("_use_raiden_glm_admission",), 1),
    "glm_pp": (("_use_raiden_glm_admission",), 4),
    "dsv4": (("_use_raiden_dsv4_admission",), 1),
    "kimi_k3": (("_uses_tp_stage3_source",), 1),
}


@pytest.mark.parametrize("family", sorted(_FAMILIES))
@pytest.mark.parametrize("flag", (True, False))
@pytest.mark.parametrize(
    ("producer", "method"),
    ((True, "mtp"), (True, "eagle3"), (True, "ngram"), (True, None), (False, "mtp")),
)
def test_fence_armed_wherever_the_flag_or_the_decision_arms_it(
    family, flag, producer, method
):
    # The fence is armed for a device drafter on a producer with
    # TPU_RAIDEN_STAGE3_REGISTER_AHEAD set, in every family, and wherever
    # the connector registers ahead (a pipeline producer with the flag off).
    from vllm_torchtpu.distributed.kv_transfer.tpu_connector import (
        _stage3_producer_family,
        stage3_register_ahead_enabled,
    )

    gates, pp_size = _FAMILIES[family]
    runner = _runner(producer=producer, method=method, pp_size=pp_size)
    with contextlib.ExitStack() as stack:
        for gate in gates:
            stack.enter_context(patch(f"{_CONNECTOR}.{gate}", return_value=True))
        stack.enter_context(
            patch(
                "vllm_torchtpu.distributed.utils.get_stage3_register_ahead_enabled",
                return_value=flag,
            )
        )
        assert _stage3_producer_family(runner.vllm_config) == family
        decision = stage3_register_ahead_enabled(runner.vllm_config)
        armed = runner._fence_spec_kv_under_token_copy

    device_drafter = method in ("mtp", "eagle3")
    assert decision == (
        producer
        and (family == "pp" or (flag and family in ("pcp_tp_dp", "glm_tp_dcp")))
    )
    flag_arms = device_drafter and producer and flag
    assert armed == (flag_arms or (device_drafter and decision))
    if flag_arms:
        assert armed


class _FakeCopyState:
    def __init__(self):
        self.fenced = 0

    def fence_pending_device_work(self):
        self.fenced += 1


def test_fence_enqueues_tensor_drafts_and_rearms_the_copy(monkeypatch):
    enqueued = []
    monkeypatch.setattr(
        "vllm_torchtpu.runner.tpu_runner.synchronize_tensors",
        lambda tensors, *, wait: enqueued.append((tensors, wait)),
    )
    runner = _runner(producer=True, method="mtp")
    drafts = torch.zeros(2, 1, dtype=torch.int32)
    state = _FakeCopyState()
    runner._fence_spec_kv_writes(state, drafts)
    assert len(enqueued) == 1 and enqueued[0][0][0] is drafts
    assert enqueued[0][1] is False
    assert state.fenced == 1
    # Sync scheduling read its drafts to the host already: re-arm only.
    runner._fence_spec_kv_writes(state, None)
    assert (len(enqueued), state.fenced) == (1, 2)
    # No sampled tokens this step: nothing to fence.
    runner._fence_spec_kv_writes(None, drafts)
    assert len(enqueued) == 1
    # Drafts the fence cannot enqueue through are refused, not skipped.
    with pytest.raises(RuntimeError, match="cannot enqueue"):
        runner._fence_spec_kv_writes(state, [drafts])
    assert state.fenced == 2
    # A producer that registers at the finish keeps the flag's fence, and
    # drafts it cannot enqueue through are left to its finish-time sync.
    with patch(f"{_CONNECTOR}.stage3_register_ahead_enabled", return_value=False):
        runner._fence_spec_kv_writes(state, drafts)
        assert (len(enqueued), state.fenced) == (2, 3)
        runner._fence_spec_kv_writes(state, [drafts])
        assert (len(enqueued), state.fenced) == (2, 4)
        # Neither the decision nor the flag: no fence.
        with patch(
            "vllm_torchtpu.distributed.utils.get_stage3_register_ahead_enabled",
            return_value=False,
        ):
            runner._fence_spec_kv_writes(state, drafts)
    assert (len(enqueued), state.fenced) == (2, 4)
