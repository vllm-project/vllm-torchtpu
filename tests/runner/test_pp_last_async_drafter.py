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
"""Tests for VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER and copy-gate fencing."""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest
import torch

from tests.runner.runner_output_test_utils import (
    _sample_tokens_runner,
    run_sample_tokens,
)
from vllm_torchtpu import envs
from vllm_torchtpu.runner import pp_last_async_drafter, pp_last_async_output
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import (
    AsyncTPUCopyState,
    AsyncTPUModelRunnerOutput,
)
from vllm_torchtpu.spec_decode.eagle3 import DraftChunkInputs, Eagle3Proposer

_DEFAULT_KV = object()


def _config(pp=8, tp=1, pcp=1, async_scheduling=False, spec=None, kv=_DEFAULT_KV):
    return NS(
        parallel_config=NS(
            pipeline_parallel_size=pp,
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
        ),
        scheduler_config=NS(async_scheduling=async_scheduling),
        speculative_config=spec,
        kv_transfer_config=kv,
    )


def test_default_off_gating(monkeypatch):
    assert envs.VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER is False
    assert pp_last_async_drafter.enabled() is False

    monkeypatch.setattr(envs, "VLLM_TPU_PP_LAST_ASYNC_OUTPUT", True, raising=False)
    # With VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER off, even a prefill-only
    # MTP drafter is still refused by decide().
    assert pp_last_async_output.decide(
        _config(spec=object()),
        is_last_stage=True,
        is_pooling_model=False,
        prefill_only_drafter=True,
    ) == (False, "speculative decoding")


def test_decide_admits_prefill_only_drafter_when_enabled(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_TPU_PP_LAST_ASYNC_OUTPUT", True, raising=False)
    monkeypatch.setattr(
        envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", True, raising=False
    )

    assert pp_last_async_output.decide(
        _config(spec=object()),
        is_last_stage=True,
        is_pooling_model=False,
        prefill_only_drafter=True,
    ) == (True, "on")
    # A verifying drafter (prefill_only_drafter=False) is still refused.
    assert pp_last_async_output.decide(
        _config(spec=object()),
        is_last_stage=True,
        is_pooling_model=False,
        prefill_only_drafter=False,
    ) == (False, "speculative decoding")
    # Other gates still apply.
    assert not pp_last_async_output.decide(
        _config(spec=object()),
        is_last_stage=False,
        is_pooling_model=False,
        prefill_only_drafter=True,
    )[0]
    assert not pp_last_async_output.decide(
        _config(pp=1, spec=object()),
        is_last_stage=True,
        is_pooling_model=False,
        prefill_only_drafter=True,
    )[0]
    assert not pp_last_async_output.decide(
        _config(async_scheduling=True, spec=object()),
        is_last_stage=True,
        is_pooling_model=False,
        prefill_only_drafter=True,
    )[0]
    assert not pp_last_async_output.decide(
        _config(spec=object()),
        is_last_stage=True,
        is_pooling_model=True,
        prefill_only_drafter=True,
    )[0]


@pytest.mark.parametrize(
    ("is_kv_producer", "pp", "flag", "expected"),
    [
        (False, 8, True, False),
        (False, 1, True, False),
        (True, 8, False, True),
        (True, 8, True, True),
        (True, 1, False, False),
        (True, 1, True, True),
    ],
)
def test_registers_ahead(is_kv_producer, pp, flag, expected):
    assert (
        pp_last_async_drafter.registers_ahead(
            is_kv_producer=is_kv_producer,
            pipeline_parallel_size=pp,
            register_ahead_flag=flag,
        )
        is expected
    )


def test_register_and_take_roots():
    runner = NS()
    assert pp_last_async_drafter.take_roots(runner) == []

    t0 = torch.tensor([1])
    t1 = torch.tensor([2])
    pp_last_async_drafter.register_root(runner, None)
    pp_last_async_drafter.register_root(runner, t0)
    pp_last_async_drafter.register_root(runner, t1)
    assert pp_last_async_drafter.take_roots(runner) == [t0, t1]
    assert pp_last_async_drafter.take_roots(runner) == []


def test_fence_enqueues_drafts_per_chunk_then_roots_then_rearms(monkeypatch):
    monkeypatch.setattr(
        pp_last_async_drafter, "_COUNT", {"fences": 0, "roots": 0}, raising=False
    )
    events: list[tuple[str, object]] = []
    copy_state = NS(fence_pending_device_work=lambda: events.append(("rearm", None)))

    c0 = torch.tensor([[1, 2]])
    c1 = torch.tensor([[3, 4]])
    r0 = torch.tensor([10])
    r1 = torch.tensor([20])

    pp_last_async_drafter.fence(
        copy_state,
        [c0, None, c1],
        [r0, None, r1],
        synchronize=lambda ts: events.append(("sync", list(ts))),
    )

    assert events == [
        ("sync", [c0]),
        ("sync", [c1]),
        ("sync", [r0, r1]),
        ("rearm", None),
    ]
    assert pp_last_async_drafter._COUNT == {"fences": 1, "roots": 4}


def test_fence_handles_empty_and_skip_controls(monkeypatch):
    monkeypatch.setattr(
        pp_last_async_drafter, "_COUNT", {"fences": 0, "roots": 0}, raising=False
    )
    events: list[str] = []
    copy_state = NS(fence_pending_device_work=lambda: events.append("rearm"))

    # No drafts, no roots: still re-arms the copy gate.
    pp_last_async_drafter.fence(
        copy_state,
        [],
        [],
        synchronize=lambda _ts: events.append("sync"),
    )
    assert events == ["rearm"]

    events.clear()
    pp_last_async_drafter.fence(
        copy_state,
        [torch.tensor([1])],
        [torch.tensor([2])],
        synchronize=lambda _ts: events.append("sync"),
        skip_dispatch=True,
        skip_fence=True,
    )
    assert events == []


def test_note_decision_logs_once_for_last_stage_prefill_only(monkeypatch):
    monkeypatch.setattr(
        pp_last_async_drafter, "_DECISION", {"logged": False}, raising=False
    )
    messages: list[str] = []
    monkeypatch.setattr(
        pp_last_async_drafter.logger,
        "info",
        lambda msg, *args: messages.append(msg % args),
    )

    # Non-last stage or non-prefill-only drafter logs nothing.
    pp_last_async_drafter.note_decision(
        True, "on", is_last_stage=False, prefill_only_drafter=True
    )
    pp_last_async_drafter.note_decision(
        True, "on", is_last_stage=True, prefill_only_drafter=False
    )
    assert messages == []

    # First qualifying call logs; subsequent calls are suppressed.
    pp_last_async_drafter.note_decision(
        True, "on", is_last_stage=True, prefill_only_drafter=True
    )
    pp_last_async_drafter.note_decision(
        False, "flag off", is_last_stage=True, prefill_only_drafter=True
    )
    assert len(messages) == 1
    assert "admitted under PP last async output" in messages[0]


def test_runner_fence_property_respects_flag_and_pp(monkeypatch):
    runner = object.__new__(TPUModelRunner)
    runner.speculative_config = NS(use_eagle=lambda: True, method="mtp")
    runner.vllm_config = NS(kv_transfer_config=NS(is_kv_producer=True))
    runner.parallel_config = NS(pipeline_parallel_size=8)
    runner._pp_is_last = True

    with patch(
        "vllm_torchtpu.runner.tpu_runner.dist_utils.get_stage3_register_ahead_enabled",
        return_value=False,
    ):
        monkeypatch.setattr(
            envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", False, raising=False
        )
        assert not runner._fence_spec_kv_under_token_copy

        monkeypatch.setattr(
            envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", True, raising=False
        )
        assert runner._copygate_registers_ahead
        assert runner._fence_spec_kv_under_token_copy


def test_runner_sample_tokens_returns_device_drafts_and_fences_copy_gate(monkeypatch):
    monkeypatch.setattr(
        envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", True, raising=False
    )
    monkeypatch.setattr(
        pp_last_async_drafter, "_COUNT", {"fences": 0, "roots": 0}, raising=False
    )
    events: list[tuple[str, object]] = []
    chunk0 = torch.tensor([[11, 12], [0, 0]], dtype=torch.int32)
    chunk1 = torch.tensor([[21, 22], [0, 0]], dtype=torch.int32)
    extra_root = torch.tensor([99], dtype=torch.int32)

    propose_kwargs: dict[str, object] = {}

    def propose(**kwargs):
        propose_kwargs.update(kwargs)
        events.append(("draft", kwargs["return_device"]))
        return [chunk0, chunk1]

    logits = torch.zeros((2, 8), dtype=torch.float32)
    logits[0, 5] = 10.0
    logits[1, 3] = 10.0
    runner = _sample_tokens_runner(
        [logits],
        [2],
        _pp_last_async_output=True,
        _is_async_drafter=True,
        _async_drafter=NS(bucketed_drafts=False),
        _mtp_prefill_only=False,
        _copygate_registers_ahead=True,
        spec_decode_manager=NS(propose_draft_token_ids=propose),
    )
    pp_last_async_drafter.register_root(runner, extra_root)

    def host_copy(chunks, lengths, **kwargs):
        state = AsyncTPUCopyState(
            chunks_cpu=[c.clone() for c in chunks],
            chunk_real_lens=list(lengths),
            copy_ready_event=NS(synchronize=lambda: None),
        )
        state.fence_pending_device_work = lambda: events.append(("rearm", None))
        return state

    def sync_tensors(tensors, *, wait):
        assert wait is False
        events.append(("sync", list(tensors)))

    with (
        patch.object(AsyncTPUCopyState, "from_device_chunks", side_effect=host_copy),
        patch(
            "vllm_torchtpu.runner.tpu_runner.synchronize_tensors",
            side_effect=sync_tensors,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        out = TPUModelRunner.sample_tokens(runner, None)

    assert isinstance(out, AsyncTPUModelRunnerOutput)
    assert propose_kwargs["return_device"] is True
    assert events == [
        ("draft", True),
        ("sync", [chunk0]),
        ("sync", [chunk1]),
        ("sync", [extra_root]),
        ("rearm", None),
    ]
    assert pp_last_async_drafter.take_roots(runner) == []


def test_qwen38_runner_sample_tokens_returns_device_drafts_and_fences_copy_gate(
    monkeypatch,
):
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.async_output import (
        QwenAsyncTPUCopyState,
        QwenAsyncTPUModelRunnerOutput,
    )
    from vllm_torchtpu.models.qwen4_exp.experimental.runner.runner import Qwen38Runner

    monkeypatch.setattr(
        envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", True, raising=False
    )
    monkeypatch.setattr(
        pp_last_async_drafter, "_COUNT", {"fences": 0, "roots": 0}, raising=False
    )
    events: list[tuple[str, object]] = []
    chunk0 = torch.tensor([[11, 12], [0, 0]], dtype=torch.int32)
    chunk1 = torch.tensor([[21, 22], [0, 0]], dtype=torch.int32)
    extra_root = torch.tensor([99], dtype=torch.int32)

    propose_kwargs: dict[str, object] = {}

    def propose(**kwargs):
        propose_kwargs.update(kwargs)
        events.append(("draft", kwargs["return_device"]))
        return [chunk0, chunk1]

    logits = torch.zeros((2, 8), dtype=torch.float32)
    logits[0, 5] = 10.0
    logits[1, 3] = 10.0
    runner = _sample_tokens_runner(
        [logits],
        [2],
        _pp_last_async_output=True,
        _is_async_drafter=True,
        _async_drafter=NS(bucketed_drafts=False),
        _mtp_prefill_only=False,
        _copygate_registers_ahead=True,
        _dp_step_other_decode=False,
        spec_decode_manager=NS(propose_draft_token_ids=propose),
    )
    runner.input_batch.no_penalties = True
    pp_last_async_drafter.register_root(runner, extra_root)

    def host_copy(chunks, lengths, **kwargs):
        state = QwenAsyncTPUCopyState(
            chunks_cpu=[c.clone() for c in chunks],
            chunk_real_lens=list(lengths),
            copy_ready_event=NS(synchronize=lambda: None),
        )
        state.fence_pending_device_work = lambda: events.append(("rearm", None))
        return state

    def sync_tensors(tensors, *, wait):
        assert wait is False
        events.append(("sync", list(tensors)))

    with (
        patch.object(
            QwenAsyncTPUCopyState, "from_device_chunks", side_effect=host_copy
        ),
        patch(
            "vllm_torchtpu.models.qwen4_exp.experimental.runner.runner.synchronize_tensors",
            side_effect=sync_tensors,
        ),
        patch(
            "vllm_torchtpu.models.qwen4_exp.experimental.runner.runner.has_kv_transfer_group",
            return_value=False,
        ),
    ):
        out = Qwen38Runner.sample_tokens(runner, None)

    assert isinstance(out, QwenAsyncTPUModelRunnerOutput)
    assert propose_kwargs["return_device"] is True
    assert events == [
        ("draft", True),
        ("sync", [chunk0]),
        ("sync", [chunk1]),
        ("sync", [extra_root]),
        ("rearm", None),
    ]
    assert pp_last_async_drafter.take_roots(runner) == []


def test_runner_sample_tokens_default_off_skips_device_drafter_path(monkeypatch):
    monkeypatch.setattr(
        envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", False, raising=False
    )
    propose_kwargs: dict[str, object] = {}

    def propose(**kwargs):
        propose_kwargs.update(kwargs)
        return None

    logits = torch.zeros((2, 8), dtype=torch.float32)
    logits[0, 5] = 10.0
    logits[1, 3] = 10.0
    runner = _sample_tokens_runner(
        [logits],
        [2],
        _pp_last_async_output=True,
        _is_async_drafter=True,
        _async_drafter=NS(bucketed_drafts=False),
        _mtp_prefill_only=False,
        _copygate_registers_ahead=True,
        spec_decode_manager=NS(propose_draft_token_ids=propose),
    )

    out = run_sample_tokens(runner)

    assert isinstance(out, AsyncTPUModelRunnerOutput)
    assert propose_kwargs["return_device"] is False


def test_eagle3_propose_returns_bucketed_chunks_when_enabled(monkeypatch):
    device = torch.device("cpu")
    speculative_config = NS(
        draft_tensor_parallel_size=1,
        method="mtp",
        draft_model_config=None,
        num_speculative_tokens=1,
    )
    vllm_config = NS(
        speculative_config=speculative_config,
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=8),
    )
    runner = NS(
        input_batch=NS(num_reqs=2, req_ids=["r0", "r1"]),
        device=device,
        requests={},
        num_tokens_paddings=[16, 32],
        uses_mrope=False,
        _pcp_enabled=False,
        _mtp_enabled=True,
        _mtp_prefill_only=True,
        _pp_last_async_output=True,
        _dp_lockstep_enabled=lambda: False,
    )
    proposer = Eagle3Proposer(runner=runner, vllm_config=vllm_config)
    chunk = DraftChunkInputs(
        input_ids=torch.zeros(4, dtype=torch.int32, device=device),
        position_ids=torch.zeros(4, dtype=torch.int32, device=device),
        query_start_loc_np=np.array([0, 1, 2], dtype=np.int32),
        start_index=0,
        num_reqs=2,
        hidden_states=torch.zeros((4, 1), device=device),
        aux_hidden_states=None,
        attn_ctx=NS(use_max_model_len=True),
        draft_lengths=None,
        sequence_layout_plan=NS(aggregate_request_aligned_tensor=lambda t, _mask: t),
    )
    proposer.draft_chunks = [chunk]
    proposer.draft_model = NS(model=NS(use_aux_hidden_state=False))
    proposer._prepare_draft_inputs = lambda *_args, **_kwargs: (
        torch.zeros(4, dtype=torch.int32, device=device),
        chunk.position_ids,
        torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device),
        np.zeros(2, dtype=np.int32),
    )
    proposer._forward_draft = lambda **_kwargs: (
        torch.tensor([[10.0], [20.0], [30.0], [40.0]], device=device),
        torch.zeros((4, 1), device=device),
    )
    proposer._draft_gather_carries = lambda hidden, positions, last_hidden, idx: (
        hidden[:4],
        positions[:4],
        last_hidden[idx],
    )
    proposer._draft_propose_token = lambda last_hidden: last_hidden[:, 0].to(
        torch.int32
    )

    monkeypatch.setattr(
        envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", True, raising=False
    )
    bucketed = proposer.propose(
        sampled_token_ids=[[1], [2]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=NS(num_scheduled_tokens={}),
        return_device=True,
    )
    # Padded [4, 1] per-chunk tensor returned without slicing to num_reqs=2.
    assert isinstance(bucketed, list)
    assert len(bucketed) == 1
    assert tuple(bucketed[0].shape) == (4, 1)
    assert bucketed[0].tolist() == [[10], [20], [30], [40]]

    # With the flag off, returns the exact sliced [num_reqs, K] tensor.
    monkeypatch.setattr(
        envs, "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER", False, raising=False
    )
    sliced = proposer.propose(
        sampled_token_ids=[[1], [2]],
        discard_sampled_tokens_req_indices=[],
        num_rejected_tokens_np=None,
        scheduler_output=NS(num_scheduled_tokens={}),
        return_device=True,
    )
    assert isinstance(sliced, torch.Tensor)
    assert tuple(sliced.shape) == (2, 1)
    assert sliced.tolist() == [[10], [20]]
