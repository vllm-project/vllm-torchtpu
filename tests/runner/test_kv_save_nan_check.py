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
"""Protect asynchronous store snapshots, chunk coverage and padding semantics."""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from runner_output_test_utils import _host_copy_state, step_runner
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
from vllm.sequence import IntermediateTensors

from vllm_torchtpu.distributed.kv_transfer import kv_save_nan_check
from vllm_torchtpu.distributed.kv_transfer.kv_save_nan_check import (
    KVSaveNanCheck,
    begin_kv_save_nan_check,
    wait_for_save_with_nan_check,
)
from vllm_torchtpu.layers.core.sequence_layout import (
    PCP_STREAMING_SEQUENCE_LAYOUT_DESCRIPTOR,
    SequenceLayoutPlan,
)
from vllm_torchtpu.runner.model_adapters import ModelAdapter
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState


@pytest.fixture
def events(monkeypatch):
    events = []

    class Event:
        ready = False
        synchronized = False

        def __init__(self):
            events.append(self)

        def record(self):
            assert not self.synchronized

        def query(self):
            return self.ready

        def synchronize(self):
            assert self.ready, "The store consumer must wait for copy readiness"
            self.synchronized = True

    monkeypatch.setattr(kv_save_nan_check, "TpuEvent", Event)
    return events


def test_earlier_chunk_and_request_mapping_survive_reused_host_buffers(events):
    check = KVSaveNanCheck()
    query = np.array([0, 2, 3])
    hidden = torch.tensor([[0.0], [float("nan")], [1.0], [float("nan")]])
    check.record(hidden, ("bad", "good"), query)
    query[:] = 0
    check.record(torch.ones(4, 1), ("later",), np.array([0, 3]))
    assert not check.is_ready()
    assert not any(event.synchronized for event in events)
    for event in events:
        event.ready = True
    assert check.is_ready()
    assert check.bad_request_ids() == {"bad"}
    assert all(event.synchronized for event in events)
    assert check.bad_request_ids() == {"bad"}


@pytest.mark.parametrize(
    "bad_row,expected",
    [
        (0, {"b"}),
        (1, set()),
        (2, {"a"}),
    ],
)
def test_pcp_repacked_tokens_ignore_padding(events, bad_row, expected):
    check = KVSaveNanCheck()
    mapping = np.array([0, 2, -1, 1, 3, 4, -1, -1])
    hidden = torch.ones(4, 2)
    hidden[bad_row, 0] = float("nan")
    check.record(hidden, ("a", "b"), np.array([0, 2, 5]), mapping[1:5])
    events[0].ready = True
    assert check.bad_request_ids() == expected


def test_steps_hold_independent_copy_events_and_verdicts(events):
    bad, good = KVSaveNanCheck(), KVSaveNanCheck()
    for check, value in [(bad, float("nan")), (good, 0.0)]:
        check.record(torch.tensor([[value]]), ("same",), np.array([0, 1]))
    events[1].ready = True
    assert good.is_ready() and not bad.is_ready()
    assert good.bad_request_ids() == set()
    events[0].ready = True
    assert bad.bad_request_ids() == {"same"}


def test_multi_connector_only_passes_snapshot_to_opted_in_stores():
    class Plain:
        calls = 0

        def wait_for_save(self):
            self.calls += 1

    class Checking:
        needs_kv_save_nan_check = False
        snapshot = None
        calls = 0

        def wait_for_save(self, nan_check=None):
            self.snapshot = nan_check
            self.calls += 1

    plain, checking, disabled = Plain(), Checking(), Checking()
    multi = object.__new__(MultiConnector)
    multi._connectors = [plain, checking, disabled]
    assert begin_kv_save_nan_check(multi) is None
    checking.needs_kv_save_nan_check = True
    check = begin_kv_save_nan_check(multi)
    assert check is not None
    wait_for_save_with_nan_check(multi, check)
    assert plain.calls == 1 and checking.snapshot is check
    assert disabled.calls == 1 and disabled.snapshot is None


def test_intermediate_tensors_records_nans_across_activations(events):
    check = KVSaveNanCheck()
    chunk_0 = IntermediateTensors(
        {
            "hidden_states": torch.tensor([[float("nan")], [1.0]]),
            "residual": torch.ones(2, 1),
        }
    )
    chunk_1 = IntermediateTensors(
        {
            "hidden_states": torch.ones(2, 1),
            "residual": torch.tensor([[1.0], [float("nan")]]),
            "topk_indices": torch.zeros((2, 1), dtype=torch.int32),
        }
    )
    check.record(chunk_0, ("bad_hidden", "good_0"), np.array([0, 1, 2]))
    check.record(chunk_1, ("good_1", "bad_residual"), np.array([0, 1, 2]))
    for event in events:
        event.ready = True
    assert check.bad_request_ids() == {"bad_hidden", "bad_residual"}


class _StubModelAdapter(ModelAdapter):
    """Records the runner's adapter calls of one step."""

    def __init__(self):
        self.calls = []
        self.token_store = torch.zeros(4, dtype=torch.int32)

    def bind_model(self, model):
        raise AssertionError("not called by execute_model")

    def begin_step(self):
        self.calls.append("begin_step")
        return self.token_store

    def prepare_inputs(self, snapshot):
        self.calls.append(snapshot)
        return {"chunk": snapshot.row_start}

    def dummy_run(
        self, num_tokens, num_reqs, profile_prefix=None, *, dp_lockstep=False
    ):
        raise AssertionError("not called by execute_model")

    def get_kv_cache_spec(self):
        raise AssertionError("not called by execute_model")

    def initialize_kv_cache(self, config):
        raise AssertionError("not called by execute_model")


@pytest.mark.parametrize("use_pcp_manager", [False, True])
@pytest.mark.parametrize("pp_is_last", [True, False])
@pytest.mark.parametrize("with_adapter", [False, True])
def test_runner_execute_model_and_sample_tokens_forward_step_nan_check(
    events, pp_is_last, use_pcp_manager, with_adapter
):
    class OptInConnector:
        needs_kv_save_nan_check = True
        snapshot = None

        def wait_for_save(self, nan_check=None):
            self.snapshot = nan_check

        def get_transfer_results(self, _finished_req_ids):
            return KVConnectorTransferResults(finished_sending={"r0"})

        def get_block_ids_with_load_errors(self):
            return set()

        def build_connector_worker_meta(self):
            return None

        def get_kv_connector_stats(self):
            return None

        def clear_connector_metadata(self):
            pass

    connector = OptInConnector()
    handoff = MagicMock()
    handoff.start_forward.return_value = IntermediateTensors(
        {"hidden_states": torch.zeros(2, 2), "residual": torch.zeros(2, 2)}
    )

    chunk_outputs = [
        (
            torch.tensor([[1.0, 2.0], [float("nan"), 1.0]])
            if pp_is_last
            else IntermediateTensors(
                {
                    "hidden_states": torch.ones(2, 2),
                    "residual": torch.tensor([[1.0, 2.0], [float("nan"), 1.0]]),
                }
            )
        ),
        (
            torch.tensor([[1.0, 2.0], [float("nan"), 1.0]])
            if pp_is_last
            else IntermediateTensors(
                {
                    "hidden_states": torch.tensor([[1.0, 2.0], [float("nan"), 1.0]]),
                    "residual": torch.ones(2, 2),
                }
            )
        ),
    ]
    chunk_attn_metadata = [{"chunk": 0}, {"chunk": 1}]
    chunk_input_ids = [
        torch.tensor([11, 12], dtype=torch.int32),
        torch.tensor([21, 0], dtype=torch.int32),
    ]
    pcp_manager = (
        SimpleNamespace(
            local_to_request_major_token_indices=None,
            maybe_select_logits_hidden_states=lambda hs: hs[:1],
            finalize_hidden_states=lambda hs: hs,
        )
        if use_pcp_manager
        else None
    )
    runner = step_runner(
        [[("r0", 2)], [("r1", 1)]],
        2,
        MagicMock(side_effect=[(out, None) for out in chunk_outputs]),
        chunk_attn_metadata=chunk_attn_metadata,
        pad_reqs_extra=3,
        chunk_input_ids=chunk_input_ids,
        _pp_handoff=None if pp_is_last else handoff,
        _pp_is_last=pp_is_last,
        _pp_take_topk_indices=lambda *_args: None,
        _pp_outgoing_tensors=lambda tensors, _rows: tensors,
        # The DP group runs 3 forwards this step, one more than this rank.
        _dp_lockstep_enabled=lambda: False,
        _dp_coordinated_step=lambda *_args, **_kwargs: (2, 3),
        _run_dp_dummy_chunk=MagicMock(),
        pcp_manager=pcp_manager,
        model_adapter=_StubModelAdapter() if with_adapter else None,
    )
    orig_prepare_inputs = runner._prepare_inputs

    def prepare_inputs(so, start_index, num_decode, num_windowed):
        res = orig_prepare_inputs(so, start_index, num_decode, num_windowed)
        if runner.pcp_manager is not None:
            valid = int(runner.query_start_loc_np[1])
            # Swap NaN row 1 away from r0's token in chunk 0 and onto r1 in chunk 1
            # so dropping local_to_request_major (falling back to arange) fails.
            runner.pcp_manager.local_to_request_major_token_indices = np.array(
                [0, -1] if valid == 2 else [-1, 0]
            )
        return res

    runner._prepare_inputs = prepare_inputs

    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 2, "r1": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )

    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=True
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        assert runner.execute_model(scheduler_output) is None
        output = runner.sample_tokens(None)

    runner._run_dp_dummy_chunk.assert_called_once_with(2)
    forwarded = [
        c.kwargs.get("model_kwargs") for c in runner.forward_model.call_args_list
    ]
    if with_adapter:
        # One begin_step per step, then one snapshot per forward chunk, whose
        # kwargs reach forward_model.
        adapter = runner.model_adapter
        assert adapter.calls[0] == "begin_step"
        snapshots = adapter.calls[1:]
        assert [s.row_start for s in snapshots] == [0, 1]
        for idx, snapshot in enumerate(snapshots):
            assert snapshot.token_store is adapter.token_store
            assert snapshot.num_requests == 1
            assert snapshot.num_tokens_padded == 2  # the step bucket
            assert snapshot.attention_metadata is chunk_attn_metadata[idx]
            assert torch.equal(snapshot.input_ids, chunk_input_ids[idx])
        assert forwarded == [{"chunk": 0}, {"chunk": 1}]
    else:
        assert forwarded == [None, None]
    assert connector.snapshot is not None
    assert len(events) == 2
    for event in events:
        event.ready = True
    expected_bad = {"r1"} if use_pcp_manager else {"r0"}
    assert connector.snapshot.bad_request_ids() == expected_bad
    assert output.kv_connector_output.finished_sending == {"r0"}


def test_runner_nan_check_asserts_pcp_mapping_is_present(events):
    class OptInConnector:
        needs_kv_save_nan_check = True

        def wait_for_save(self, nan_check=None):
            pass

    connector = OptInConnector()
    runner = step_runner(
        [[("r0", 2)]],
        2,
        MagicMock(return_value=(torch.ones(2, 2), None)),
        _pp_handoff=None,
        _pp_is_last=True,
        _pp_take_topk_indices=lambda *_args: None,
        _dp_lockstep_enabled=lambda: False,
        _dp_coordinated_step=lambda *_args, **_kwargs: (None, 1),
        _run_dp_dummy_chunk=MagicMock(),
        pcp_manager=SimpleNamespace(local_to_request_major_token_indices=None),
    )
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=2,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 2},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )
    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=True
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        pytest.raises(AssertionError, match="local-to-request-major token indices"),
    ):
        runner.execute_model(scheduler_output)


def test_runner_legacy_pcp_sequence_layout_nan_check_uses_token_slice(events):
    class OptInConnector:
        needs_kv_save_nan_check = True
        snapshot = None

        def wait_for_save(self, nan_check=None):
            self.snapshot = nan_check

        def get_transfer_results(self, _finished_req_ids):
            return KVConnectorTransferResults()

        def get_block_ids_with_load_errors(self):
            return set()

        def build_connector_worker_meta(self):
            return None

        def get_kv_connector_stats(self):
            return None

        def clear_connector_metadata(self):
            pass

    connector = OptInConnector()
    # Local rows [0, 1] are both NaN; token_slice=slice(2, 4) picks [1, -1]
    # from packed_to_request=[0, 2, 1, -1], so only r1 is bad (arange gives
    # {"r0", "r1"}, unsliced gives {"r0", "r2"}, identity slice gives {"r2"}).
    hidden_states = torch.tensor([[float("nan"), 1.0], [float("nan"), 1.0]])
    runner = step_runner(
        [[("r0", 1), ("r1", 1), ("r2", 1)]],
        2,
        MagicMock(return_value=(hidden_states, None)),
        _pp_handoff=None,
        _pp_is_last=True,
        _pp_take_topk_indices=lambda *_args: None,
        _dp_lockstep_enabled=lambda: False,
        _dp_coordinated_step=lambda *_args, **_kwargs: (None, 1),
        _run_dp_dummy_chunk=MagicMock(),
        pcp_manager=None,
        sequence_layout_planner=SimpleNamespace(
            maybe_select_logits_hidden_states=lambda hs, _plan, idx: torch.zeros(
                (idx.shape[0], hs.shape[1]), dtype=hs.dtype
            )
        ),
    )
    orig_prepare_inputs = runner._prepare_inputs

    def prepare_inputs(so, start_index, num_decode, num_windowed):
        res = orig_prepare_inputs(so, start_index, num_decode, num_windowed)
        runner._last_sequence_layout_plan = SequenceLayoutPlan(
            descriptor=PCP_STREAMING_SEQUENCE_LAYOUT_DESCRIPTOR,
            token_slice=slice(2, 4),
            global_num_tokens=3,
            global_padded_num_tokens=4,
            local_num_tokens=1,
            local_padded_num_tokens=2,
            _packed_to_request_major_token_indices=np.array(
                [0, 2, 1, -1], dtype=np.int32
            ),
        )
        return res

    runner._prepare_inputs = prepare_inputs

    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=3,
        scheduled_encoder_inputs={},
        num_scheduled_tokens={"r0": 1, "r1": 1, "r2": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
    )

    with (
        patch(
            "vllm_torchtpu.runner.tpu_runner.has_kv_transfer_group", return_value=True
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.get_kv_transfer_group",
            return_value=connector,
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_forward_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch(
            "vllm_torchtpu.runner.tpu_runner.set_vllm_model_wrapper_context",
            side_effect=lambda *_a, **_kw: contextlib.nullcontext(),
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        assert runner.execute_model(scheduler_output) is None
        runner.sample_tokens(None)

    assert connector.snapshot is not None
    assert len(events) == 1
    events[0].ready = True
    assert connector.snapshot.bad_request_ids() == {"r1"}
