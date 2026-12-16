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
"""`TPUModelRunner` drives the encoder-cache (EC) connector around the
multimodal encoder and returns the connector's output with the step."""

import contextlib
import copy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from ec_connector_test_utils import RecordingECConnector, active_ec_connector
from runner_output_test_utils import _host_copy_state, step_runner
from vllm.config.ec_transfer import ECTransferConfig
from vllm.distributed.ec_transfer.ec_connector.base import ECConnectorMetadata
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
)
from vllm.v1.worker.gpu.ec_connector import NO_OP_EC_CONNECTOR

from vllm_torchtpu.runner import tpu_runner
from vllm_torchtpu.runner.tpu_runner import TPUModelRunner
from vllm_torchtpu.runner.tpu_runner_async_output import AsyncTPUCopyState
from vllm_torchtpu.runner.vllm_v1.worker.gpu_model_runner import GPUModelRunner


def _run_step(connector, encoder_cache, *, encoder_inputs, encode=lambda: None):
    """One single-token step of request `r0` through the real `execute_model`
    and `sample_tokens` on a multimodal runner. `encode` stands in for the
    encoder forward; `synchronize_tensors` appends "sync" to the connector's
    events."""
    runner = step_runner(
        [[("r0", 1)]],
        4,
        MagicMock(return_value=(torch.zeros(4, 8), None)),
        supports_mm_inputs=True,
        _ec_connector=active_ec_connector(connector, encoder_cache),
        _dp_lockstep_enabled=lambda: False,
        _execute_mm_encoder=lambda _so: encode(),
        _gather_mm_embeddings=lambda _so: ([], torch.zeros(1, dtype=torch.bool)),
    )
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=1,
        scheduled_encoder_inputs=encoder_inputs,
        num_scheduled_tokens={"r0": 1},
        finished_req_ids=set(),
        has_structured_output_requests=False,
        ec_connector_metadata=ECConnectorMetadata(),
    )

    def no_context(*_args, **_kwargs):
        return contextlib.nullcontext()

    with (
        patch.object(tpu_runner, "has_kv_transfer_group", return_value=False),
        patch.object(tpu_runner, "set_forward_context", side_effect=no_context),
        patch.object(
            tpu_runner, "set_vllm_model_wrapper_context", side_effect=no_context
        ),
        patch.object(
            tpu_runner,
            "synchronize_tensors",
            side_effect=lambda wait=True: connector.events.append(
                "sync" if wait else "sync_without_wait"
            ),
        ),
        patch.object(
            AsyncTPUCopyState, "from_device_chunks", side_effect=_host_copy_state
        ),
    ):
        assert runner.execute_model(scheduler_output) is None
        return runner.sample_tokens(None)


def test_step_loads_held_encoder_outputs_before_the_encoder_runs():
    held = torch.ones(4, 8)
    connector = RecordingECConnector(
        consumer=True, held={"image": held}, finished={"r0"}
    )
    encoder_cache: dict[str, torch.Tensor] = {}
    cache_at_encode = []

    output = _run_step(
        connector,
        encoder_cache,
        encoder_inputs={},
        encode=lambda: cache_at_encode.append(dict(encoder_cache)),
    )

    assert cache_at_encode == [{"image": held}]
    assert connector.events == ["start_load", "get_finished"]
    assert output.ec_connector_output.finished_recving == {"r0"}


def test_step_publishes_new_encoder_outputs_after_the_encoder_is_enqueued():
    connector = RecordingECConnector(producer=True, consumer=True)
    encoder_cache: dict[str, torch.Tensor] = {}

    def encode():
        connector.events.append("encode")
        encoder_cache["image"] = torch.ones(4, 8)

    _run_step(connector, encoder_cache, encoder_inputs={"r0": [0]}, encode=encode)

    assert connector.events == [
        "start_save",
        "start_load",
        "sync",
        "encode",
        "sync_without_wait",
        "save:image",
        "get_finished",
    ]


def test_step_with_nothing_to_report_returns_no_ec_connector_output():
    """A decode step, on which the connector moves nothing."""
    connector = RecordingECConnector(consumer=True)

    output = _run_step(connector, {}, encoder_inputs={})

    assert connector.events == ["start_load", "get_finished"]
    assert output.ec_connector_output is None


def _zero_token_runner(ec_connector) -> TPUModelRunner:
    runner = object.__new__(TPUModelRunner)
    runner.execute_model_state = None
    runner._adaptive_verification = None
    runner._routed_experts = None
    runner.scheduler_config = SimpleNamespace(async_scheduling=False)
    runner.vllm_config = MagicMock()
    runner._ec_connector = ec_connector
    runner._update_states = MagicMock()
    return runner


def _zero_token_step(runner, *, kv_transfer, ec_transfer):
    scheduler_output = SimpleNamespace(
        total_num_scheduled_tokens=0,
        ec_connector_metadata=ECConnectorMetadata() if ec_transfer else None,
        finished_req_ids=set(),
    )
    with (
        patch.object(tpu_runner, "has_kv_transfer_group", return_value=kv_transfer),
        patch.object(tpu_runner, "has_ec_transfer", return_value=ec_transfer),
    ):
        return runner.execute_model(scheduler_output)


def test_zero_token_step_without_connectors_returns_the_shared_empty_output():
    runner = _zero_token_runner(NO_OP_EC_CONNECTOR)

    output = _zero_token_step(runner, kv_transfer=False, ec_transfer=False)

    assert output is EMPTY_MODEL_RUNNER_OUTPUT


def test_zero_token_step_reports_finished_ec_transfers():
    connector = RecordingECConnector(consumer=True, finished={"r0"})
    runner = _zero_token_runner(active_ec_connector(connector, {}))

    output = _zero_token_step(runner, kv_transfer=False, ec_transfer=True)

    assert output.ec_connector_output.finished_recving == {"r0"}
    assert EMPTY_MODEL_RUNNER_OUTPUT.ec_connector_output is None


def test_zero_token_step_returns_both_kv_and_ec_connector_outputs():
    connector = RecordingECConnector(consumer=True, finished={"r0"})
    runner = _zero_token_runner(active_ec_connector(connector, {}))
    kv_output = copy.copy(EMPTY_MODEL_RUNNER_OUTPUT)
    kv_output.kv_connector_output = KVConnectorOutput(finished_sending={"r1"})
    runner.kv_connector_no_forward = MagicMock(return_value=kv_output)

    output = _zero_token_step(runner, kv_transfer=True, ec_transfer=True)

    assert output.kv_connector_output.finished_sending == {"r1"}
    assert output.ec_connector_output.finished_recving == {"r0"}


@pytest.mark.parametrize(
    "ec_role,encoder_inputs,warns",
    [
        ("ec_consumer", {"r0": [0]}, True),
        ("ec_consumer", {}, False),
        ("ec_both", {"r0": [0]}, False),
        ("ec_producer", {"r0": [0]}, False),
        (None, {"r0": [0]}, False),
    ],
)
def test_ec_consumer_warns_when_it_runs_the_encoder_itself(
    ec_role, encoder_inputs, warns
):
    runner = object.__new__(TPUModelRunner)
    runner.model = None
    runner.model_config = None
    runner.encoder_cudagraph_manager = None
    runner.vllm_config = SimpleNamespace(
        ec_transfer_config=(
            ECTransferConfig(ec_connector="OutOfTreeConnector", ec_role=ec_role)
            if ec_role is not None
            else None
        )
    )
    scheduler_output = SimpleNamespace(scheduled_encoder_inputs=encoder_inputs)

    with (
        patch.object(
            tpu_runner,
            "chunked_video_encoding",
            side_effect=lambda *_args: contextlib.nullcontext(),
        ),
        patch.object(GPUModelRunner, "_execute_mm_encoder", return_value=[]),
        patch.object(tpu_runner.logger, "warning_once") as warning_once,
    ):
        runner._execute_mm_encoder(scheduler_output)

    assert warning_once.call_count == int(warns)
